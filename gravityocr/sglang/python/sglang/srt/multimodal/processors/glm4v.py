import asyncio
import concurrent.futures
import os
import threading
import time
from typing import List, Union

from sglang.srt.layers.rotary_embedding import MRotaryEmbedding
from sglang.srt.managers.schedule_batch import MultimodalProcessorOutput
from sglang.srt.models.glm4v import Glm4vForConditionalGeneration
from sglang.srt.models.glm4v_moe import Glm4vMoeForConditionalGeneration
from sglang.srt.multimodal.processors.base_processor import (
    BaseMultimodalProcessor as SGLangBaseProcessor,
)
from sglang.srt.multimodal.processors.base_processor import (
    MultimodalSpecialTokens,
)

try:
    from sglang.srt.models.glm_ocr import GlmOcrForConditionalGeneration
except ImportError:
    GlmOcrForConditionalGeneration = None


# ---- hackathon (x10): 이미지 전처리 계측 + 이벤트 루프 밖 실행 ------------------------------------------
# 원본 process_mm_data_async 는 async 이지만 본문이 전부 동기라서, 토크나이저 워커의 이벤트 루프를 요청마다
# 통째로 막는다 (이미지 디코드 -> HF 프로세서 -> .to("cpu")). 요청이 한 줄로 처리된다.
#   SS_MM_THREADS=0 (기본): 원본과 같은 동작 + 계측만.
#   SS_MM_THREADS=N       : 전처리를 N 개 스레드에서 실행해 이벤트 루프를 풀어 준다.
#   SS_MM_LOCK=1 (기본)   : HF 프로세서 호출(토크나이저 포함)은 한 번에 하나만. 0 = 완전 병렬(스레드 안전성 미검증).
#   SS_MM_STATS_EVERY=100 : 이 요청 수마다 평균 시간을 한 줄 출력 ("[ss-mm] ...").
_SS_MM_THREADS = int(os.environ.get("SS_MM_THREADS", "0") or 0)
_SS_MM_LOCK = os.environ.get("SS_MM_LOCK", "1") != "0"
_SS_MM_STATS_EVERY = int(os.environ.get("SS_MM_STATS_EVERY", "100") or 100)
#   SS_MM_DEVICE=cpu      : HF 이미지 프로세서를 GPU 가 아니라 CPU 에서 실행한다 (기본: 원본대로 cuda).
#                           원본은 토크나이저 워커 프로세스가 GPU 에서 리사이즈한 뒤 CPU 로 내려서 스케줄러로 보낸다.
#                           그 GPU 는 스케줄러(모델) 프로세스와 같은 장치라 두 프로세스가 번갈아 쓴다.
_SS_MM_DEVICE = os.environ.get("SS_MM_DEVICE", "")
#   SS_MM_SCALE=0.8        : 입력 크롭을 가로세로 0.8 배로 줄인 뒤 처리한다 (기본 1.0 = 끔). 패치 수가 scale^2 로 줄어
#                            ViT, prefill, 전처리가 모두 가벼워진다. 모델 입력이 바뀌므로 품질을 반드시 확인할 것.
#   SS_MM_SCALE_TEXT / _TABLE / _FORMULA : 과제별 배율 (요청의 과제 프롬프트로 구분). 없으면 SS_MM_SCALE 을 쓴다.
#   SS_MM_SCALE_MINPIX=N   : 픽셀 수가 N 이하인 작은 크롭은 줄이지 않는다 (기본 0 = 전부 줄임).
#   SS_MM_MAXPIX=N         : 배율 적용 후에도 픽셀 수가 N 을 넘으면 N 에 맞춰 더 줄인다 (기본 0 = 끔).
#                            401408 = 패치 2048 개 = ViT 그래프가 덮는 최대 크기.
def _ss_f(name, default):
    v = os.environ.get(name, "")
    return float(v) if v else default


_SS_MM_SCALE = _ss_f("SS_MM_SCALE", 1.0)
_SS_MM_SCALE_BY_TASK = {
    "text": _ss_f("SS_MM_SCALE_TEXT", _SS_MM_SCALE),
    "table": _ss_f("SS_MM_SCALE_TABLE", _SS_MM_SCALE),
    "formula": _ss_f("SS_MM_SCALE_FORMULA", _SS_MM_SCALE),
}
_SS_MM_SCALE_MINPIX = int(os.environ.get("SS_MM_SCALE_MINPIX", "0") or 0)
_SS_MM_MAXPIX = int(os.environ.get("SS_MM_MAXPIX", "0") or 0)
# 과제별 상한: SS_MM_MAXPIX_TEXT / _TABLE / _FORMULA. 없으면 SS_MM_MAXPIX 를 쓴다.
_SS_MM_MAXPIX_BY_TASK = {
    t: int(os.environ.get(f"SS_MM_MAXPIX_{t.upper()}", "") or _SS_MM_MAXPIX) for t in ("text", "table", "formula")
}
_SS_MM_RESIZE_ON = any(v > 0 for v in _SS_MM_MAXPIX_BY_TASK.values()) or any(
    v < 1.0 for v in _SS_MM_SCALE_BY_TASK.values()
)


#   SS_MM_VALCACHE=1 (기본 0 = 끔): HF 프로세서가 호출마다 하는 kwargs 검증에서, 검증용 클래스를 한 번만 만든다.
#       transformers 의 ProcessorMixin._merge_kwargs 는 호출마다 huggingface_hub.dataclasses.validate_typed_dict 를 부르고,
#       그 함수는 매번 TypedDict 를 make_dataclass 로 새 dataclass 로 바꾼다(내부에서 exec 로 __init__/__repr__/__eq__ 를
#       생성. exec 마다 filelock 의 감사 훅도 돈다). 요청마다 같은 필드로 같은 클래스를 다시 만드는 일이라, 필드 구성이
#       같으면 처음 만든 클래스를 다시 쓴다. 검증 자체(strict_cls(**data))는 매번 그대로 수행한다. 모델 입력은 바뀌지 않는다.
_SS_MM_VALCACHE = os.environ.get("SS_MM_VALCACHE", "0") == "1"


def _ss_install_valcache():
    try:
        import huggingface_hub.dataclasses as _hd

        orig = _hd._build_strict_cls_from_typed_dict
        if getattr(orig, "_ss_cached", False):
            return
        cache = {}

        def cached(schema):
            try:
                ann = schema.__annotations__
                key = (schema.__name__, getattr(schema, "__total__", True), tuple((k, id(v)) for k, v in ann.items()))
            except Exception:
                return orig(schema)
            hit = cache.get(key)
            if hit is None:
                # 키에 쓴 id() 가 재사용되지 않도록 주석 객체들을 함께 붙잡아 둔다
                hit = cache[key] = (orig(schema), tuple(ann.values()))
                if len(cache) in (1, 2, 4, 8, 16, 64):
                    print(f"[ss-mm] valcache: {len(cache)} strict class(es) built ({schema.__name__}, {len(ann)} fields)", flush=True)
            return hit[0]

        cached._ss_cached = True
        _hd._build_strict_cls_from_typed_dict = cached
        print("[ss-mm] valcache ON: validate_typed_dict reuses its strict dataclass per field set", flush=True)
    except Exception as e:      # 내부 이름이 바뀐 버전이면 그대로 둔다
        print(f"[ss-mm] valcache OFF: {e!r}", flush=True)


if _SS_MM_VALCACHE:
    _ss_install_valcache()


def _ss_task(input_text):
    if isinstance(input_text, str):
        if "Table Recognition" in input_text:
            return "table"
        if "Formula Recognition" in input_text:
            return "formula"
    return "text"


def _ss_downscale(im, scale, maxpix=0):
    """PIL 이미지만 줄인다. 결과 크기는 28 의 배수로 맞춰 HF 프로세서의 재샘플링이 한 번 더 일어나지 않게 한다."""
    try:
        w, h = im.size
    except Exception:          # 텐서나 dict (전처리된 입력) 는 그대로
        return im
    if not hasattr(im, "resize"):
        return im
    s = scale if (scale < 1.0 and w * h > _SS_MM_SCALE_MINPIX) else 1.0
    if maxpix > 0 and w * h * s * s > maxpix:
        s = (maxpix / float(w * h)) ** 0.5
    if s >= 1.0:
        return im
    from PIL import Image

    nw = max(28, int(round(w * s / 28.0)) * 28)
    nh = max(28, int(round(h * s / 28.0)) * 28)
    if nw >= w and nh >= h:
        return im
    return im.resize((nw, nh), Image.BICUBIC)


class Glm4vImageProcessor(SGLangBaseProcessor):
    models = [
        m
        for m in [
            Glm4vForConditionalGeneration,
            Glm4vMoeForConditionalGeneration,
            GlmOcrForConditionalGeneration,
        ]
        if m is not None
    ]

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        # SS_GLM_PV_BF16=1 (default off): cast pixel_values to bf16 on the GPU in the TM, before the
        # .to("cpu") in base_processor.process_mm_data (half the bytes through D2H / shm / zmq / H2D). The scheduler's
        # get_image_feature casts the same fp32 CUDA tensor to the same bf16 today (.type(visual.dtype)), so the values
        # are identical; only for a bf16 model.
        if os.environ.get("SS_GLM_PV_BF16", "0") == "1":
            dt = str(getattr(hf_config, "torch_dtype", None) or getattr(hf_config, "dtype", None) or "")
            ok = "bfloat16" in dt and str(getattr(server_args, "dtype", "auto")) in ("auto", "bfloat16")
            self._ss_pv_bf16 = ok
            print(f"[ss-glm-pv-bf16] {'ON' if ok else 'OFF'} (model dtype {dt}, server dtype {getattr(server_args, 'dtype', None)})",
                  flush=True)

        self._ss_pool = (
            concurrent.futures.ThreadPoolExecutor(max_workers=_SS_MM_THREADS, thread_name_prefix="ss-mm")
            if _SS_MM_THREADS > 0 else None
        )
        self._ss_proc_lock = threading.Lock()
        self._ss_stat_lock = threading.Lock()
        self._ss_stat = {"n": 0, "load": 0.0, "wait": 0.0, "proc": 0.0, "rope": 0.0, "t_first": None, "inflight": 0, "max_inflight": 0}
        print(f"[ss-mm] threads={_SS_MM_THREADS} lock={int(_SS_MM_LOCK)} device={_SS_MM_DEVICE or 'orig(cuda)'} scale={_SS_MM_SCALE_BY_TASK} minpix={_SS_MM_SCALE_MINPIX} maxpix={_SS_MM_MAXPIX_BY_TASK} io_workers={os.environ.get('SGLANG_IO_WORKERS', 4)} pid={os.getpid()}", flush=True)

        # GLM-V specific tokens
        self.IMAGE_TOKEN = "<|image|>"
        self.VIDEO_TOKEN = "<|video|>"
        self.IMAGE_START_TOKEN = "<|begin_of_image|>"
        self.IMAGE_END_TOKEN = "<|end_of_image|>"
        self.VIDEO_START_TOKEN = "<|begin_of_video|>"
        self.VIDEO_END_TOKEN = "<|end_of_video|>"

        # Token IDs
        self.IM_TOKEN_ID = hf_config.image_token_id
        self.VIDEO_TOKEN_ID = hf_config.video_token_id
        self.IMAGE_START_TOKEN_ID = hf_config.image_start_token_id
        self.IMAGE_END_TOKEN_ID = hf_config.image_end_token_id
        self.VIDEO_START_TOKEN_ID = hf_config.video_start_token_id
        self.VIDEO_END_TOKEN_ID = hf_config.video_end_token_id

        # Vision config
        self.IMAGE_FACTOR = 28
        self.MIN_PIXELS = 112 * 112
        self.MAX_PIXELS = 30000 * 28 * 28 * 2

        self.mm_tokens = MultimodalSpecialTokens(
            image_token=self.IMAGE_TOKEN,
            image_token_id=self.IM_TOKEN_ID,
            video_token=self.VIDEO_TOKEN,
            # Note: For GLM4v videos, it uses the video token before tokenization but uses image token after tokenization
            video_token_id=self.IM_TOKEN_ID,
        ).build(_processor)

    def compute_mrope_positions(self, input_ids, mm_items):
        image_grid_thw = None
        video_grid_thw = None
        for item in mm_items:
            if "image_grid_thw" in item.model_specific_data:
                image_grid_thw = item.model_specific_data["image_grid_thw"]
            if "video_grid_thw" in item.model_specific_data:
                video_grid_thw = item.model_specific_data["video_grid_thw"]

        import torch

        input_ids_tensor = torch.tensor(input_ids, dtype=torch.long).unsqueeze(0)
        attention_mask = torch.ones_like(input_ids_tensor)
        mrope_positions, mrope_position_delta = MRotaryEmbedding.get_rope_index_glm4v(
            input_ids=input_ids_tensor,
            hf_config=self.hf_config,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
        )
        return mrope_positions.squeeze(1), mrope_position_delta

    def process_mm_data(self, input_text, images=None, videos=None, audios=None, **kwargs):
        if _SS_MM_DEVICE != "cpu" or not images or videos or audios:
            return super().process_mm_data(input_text, images=images, videos=videos, audios=audios, **kwargs)
        import torch

        result = self._processor.__call__(
            text=[input_text], padding=True, return_tensors="pt", images=images, device="cpu", **kwargs
        )
        if getattr(self, "_ss_pv_bf16", False):   # 원본과 같은 bf16 전송 (스케줄러가 어차피 같은 캐스팅을 한다)
            _pv = result.get("pixel_values")
            if isinstance(_pv, torch.Tensor) and _pv.dtype == torch.float32:
                result["pixel_values"] = _pv.to(torch.bfloat16)
        return result

    def _ss_process_sync(self, image_data, input_text, request_obj):
        st = self._ss_stat
        with self._ss_stat_lock:
            if st["t_first"] is None:
                st["t_first"] = time.perf_counter()
            st["inflight"] += 1
            st["max_inflight"] = max(st["max_inflight"], st["inflight"])
        t0 = time.perf_counter()
        base_output = self.load_mm_data(
            prompt=input_text,
            image_data=image_data,
            video_data=request_obj.video_data,
            multimodal_tokens=self.mm_tokens,
        )

        if base_output.videos:
            base_output.videos = request_obj.video_data
        if _SS_MM_RESIZE_ON and base_output.images:
            _tk = _ss_task(input_text)
            _sc, _mp = _SS_MM_SCALE_BY_TASK[_tk], _SS_MM_MAXPIX_BY_TASK[_tk]
            base_output.images = [_ss_downscale(im, _sc, _mp) for im in base_output.images]
        t1 = time.perf_counter()
        if _SS_MM_LOCK and self._ss_pool is not None:
            self._ss_proc_lock.acquire()
        t2 = time.perf_counter()
        try:
            mm_items, input_ids, ret = self.process_and_combine_mm_data(
                base_output, self.mm_tokens
            )
        finally:
            if _SS_MM_LOCK and self._ss_pool is not None:
                self._ss_proc_lock.release()
        t3 = time.perf_counter()

        input_ids = input_ids.flatten()
        mrope_positions, mrope_position_delta = MRotaryEmbedding.get_rope_index_glm4v(
            input_ids=input_ids.unsqueeze(0),
            hf_config=self.hf_config,
            image_grid_thw=getattr(ret, "image_grid_thw", None),
            video_grid_thw=getattr(ret, "video_grid_thw", None),
            attention_mask=getattr(ret, "attention_mask", None),
        )
        mrope_positions = mrope_positions.squeeze(1)

        out = MultimodalProcessorOutput(
            input_ids=input_ids.tolist(),
            mm_items=mm_items,
            im_token_id=self.mm_tokens.image_token_id,
            video_token_id=self.mm_tokens.video_token_id,
            mrope_positions=mrope_positions,
            mrope_position_delta=mrope_position_delta,
        )
        t4 = time.perf_counter()
        with self._ss_stat_lock:
            st["inflight"] -= 1
            st["n"] += 1
            st["load"] += t1 - t0
            st["wait"] += t2 - t1
            st["proc"] += t3 - t2
            st["rope"] += t4 - t3
            if st["n"] % _SS_MM_STATS_EVERY == 0:
                n, el = _SS_MM_STATS_EVERY, t4 - st["t_first"]
                print(
                    f"[ss-mm] n={st['n']} 최근 {n}건 평균: load={st['load'] / n * 1e3:.1f}ms lock대기={st['wait'] / n * 1e3:.1f}ms "
                    f"proc={st['proc'] / n * 1e3:.1f}ms rope+pack={st['rope'] / n * 1e3:.1f}ms | "
                    f"구간 {el:.2f}s = {n / el:.0f} req/s, 동시 최대 {st['max_inflight']}",
                    flush=True,
                )
                st.update(load=0.0, wait=0.0, proc=0.0, rope=0.0, t_first=None, max_inflight=0)
        return out

    async def process_mm_data_async(
        self,
        image_data: List[Union[str, bytes]],
        input_text,
        request_obj,
        *args,
        **kwargs,
    ):
        if self._ss_pool is None:
            return self._ss_process_sync(image_data, input_text, request_obj)
        return await asyncio.get_running_loop().run_in_executor(
            self._ss_pool, self._ss_process_sync, image_data, input_text, request_obj
        )
