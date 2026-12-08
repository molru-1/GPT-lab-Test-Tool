# -*- coding: utf-8 -*-
"""Rust GUI가 호출하는 백엔드. 레포(src/)의 코드를 그대로 쓴다.

    python gui_backend.py --repo <레포> devices
    python gui_backend.py --repo <레포> train  --opts '<JSON>'
    python gui_backend.py --repo <레포> sample --opts '<JSON>'

결과는 stdout 한 줄씩 출력한다 (GUI가 그대로 로그에 보여줌).
"""
import argparse
import json
import sys
from pathlib import Path


def pick_device(torch, name):
    """name: auto | cuda | mps | xpu | directml | cpu.  shortcut: 여러 GPU면 첫 번째만 사용."""
    def has(n):
        if n == "cuda":
            return torch.cuda.is_available()          # NVIDIA, 그리고 ROCm 빌드의 AMD
        if n == "mps":
            return torch.backends.mps.is_available()  # Apple
        if n == "xpu":
            return hasattr(torch, "xpu") and torch.xpu.is_available()  # Intel
        if n == "directml":
            try:
                import torch_directml  # noqa: F401   # Windows의 AMD/Intel/NVIDIA 공용 (선택 설치)
                return True
            except ImportError:
                return False
        return n == "cpu"

    order = ["cuda", "mps", "xpu", "directml", "cpu"] if name == "auto" else [name]
    for n in order:
        if has(n):
            if n == "directml":
                import torch_directml
                return torch_directml.device()
            return torch.device(n)
    raise RuntimeError(f"'{name}' 장치를 쓸 수 없습니다. `devices`로 사용 가능 목록을 확인하세요.")


def cmd_devices(torch):
    out = [{"id": "auto", "name": "자동 선택"}, {"id": "cpu", "name": "CPU"}]
    if torch.cuda.is_available():
        out.append({"id": "cuda", "name": "CUDA/ROCm: " + torch.cuda.get_device_name(0)})
    if torch.backends.mps.is_available():
        out.append({"id": "mps", "name": "Apple GPU (MPS)"})
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        out.append({"id": "xpu", "name": "Intel GPU (XPU)"})
    try:
        import torch_directml
        out.append({"id": "directml", "name": "DirectML: " + torch_directml.device_name(0)})
    except Exception:
        pass
    print("DEVICES " + json.dumps({"torch": torch.__version__, "devices": out}, ensure_ascii=False), flush=True)


def build_config(o, configs):
    base = {"Smoke": (configs.SMOKE_CONFIG, configs.SMOKE_TRAIN, configs.SMOKE_DATA),
            "Light": (configs.LIGHT_CONFIG, configs.LIGHT_TRAIN, configs.LIGHT_DATA),
            "Basic": (configs.BASIC_CONFIG, configs.BASIC_TRAIN, configs.BASIC_DATA)}[o["preset"]]
    cfg, tr, data = (dict(x) for x in base)
    for k in ("emb_dim", "n_layers", "n_heads", "context_length", "drop_rate"):
        if o.get(k) not in (None, ""):
            cfg[k] = o[k]
    for k in ("batch_size", "learning_rate", "weight_decay", "grad_clip", "eval_freq", "eval_iter"):
        if o.get(k) not in (None, ""):
            tr[k] = o[k]
    if o.get("chars") not in (None, ""):
        data["chars"] = o["chars"]
    if o.get("vocab_size") not in (None, ""):
        cfg["vocab_size"] = o["vocab_size"]
    tr["num_epochs"] = o.get("epochs") or tr["num_epochs"]
    if cfg["emb_dim"] % cfg["n_heads"]:
        raise ValueError(f"emb_dim({cfg['emb_dim']})은 n_heads({cfg['n_heads']})로 나누어떨어져야 합니다.")
    return cfg, tr, data


def cmd_train(o, repo, torch):
    import configs
    from bpe import BPETokenizer
    from dataset import create_dataloader_v1
    from model import GPTModel
    from train import load_checkpoint, train_model_simple
    from utils import count_parameters, set_seed

    resume = o.get("resume_run")  # 이어서 학습(파인튜닝): 기존 실행의 모델·vocab·config를 이어받는다
    if resume:
        base = Path(o["out_dir"]) / resume
        if not (base / "ckpt.pth").exists():
            raise ValueError(f"{base}에 이어받을 학습 결과가 없습니다.")
        size_keys = ("emb_dim", "n_layers", "n_heads", "context_length", "drop_rate", "vocab_size")
        _, tr_cfg, data = build_config({k: v for k, v in o.items() if k not in size_keys}, configs)
        cfg = json.loads((base / "config.json").read_text(encoding="utf-8"))  # 크기 옵션은 무시
        print(f"이어서 학습: {base} (모델 크기 옵션은 무시, 저장된 config 사용)", flush=True)
    else:
        cfg, tr_cfg, data = build_config(o, configs)
    files = sorted(Path(o["data_dir"]).glob("*.txt"))
    if not files:
        raise ValueError(f"{o['data_dir']}에 .txt 파일이 없습니다.")
    text = "\n".join(f.read_text(encoding="utf-8", errors="ignore") for f in files)
    if data["chars"] > 0:
        text = text[: data["chars"]]
    cut = int(len(text) * 0.9)
    print(f"파일 {len(files)}개, 사용 글자 {len(text):,}자", flush=True)

    out = Path(o["out_dir"]) / o["run_name"]
    out.mkdir(parents=True, exist_ok=True)
    if resume:
        tok = BPETokenizer().load(base / "vocab.json")  # 기존 vocab 고정: 모델 어휘와 같아야 함
        print(f"vocab 재사용: 어휘 {len(tok.id_to_token)}개 (BPE 건너뜀)", flush=True)
    elif o.get("vocab_file"):
        tok = BPETokenizer().load(o["vocab_file"])
        print(f"vocab 재사용: 어휘 {len(tok.id_to_token)}개 (BPE 건너뜀)", flush=True)
    else:
        print("BPE 학습 중... (글자가 많으면 오래 걸립니다)", flush=True)
        tok = BPETokenizer(cfg["vocab_size"]).train(text)
    cfg["vocab_size"] = len(tok.id_to_token)  # 모델 어휘 = tokenizer 어휘
    tok.save(out / "vocab.json")
    (out / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    ctx = cfg["context_length"]
    tr = create_dataloader_v1(text[:cut], tok, tr_cfg["batch_size"], ctx, ctx, drop_last=True, shuffle=True)
    va = create_dataloader_v1(text[cut:], tok, tr_cfg["batch_size"], ctx, ctx, drop_last=False, shuffle=False)
    if len(tr) == 0 or len(va) == 0:
        raise ValueError("데이터가 너무 적습니다. 글자 수를 늘리거나 batch/context를 줄이세요.")

    set_seed(int(o.get("seed") or 42))
    device = pick_device(torch, o.get("device", "auto"))
    model = GPTModel(cfg).to(device)
    if resume:
        load_checkpoint(model, None, str(base / "ckpt.pth"), device)  # shortcut: optimizer 상태는 새로 시작
        if base.resolve() == out.resolve():
            print("주의: 실행 이름이 같아 기존 결과를 덮어씁니다.", flush=True)
    print(f"device {device} | 파라미터 {count_parameters(model):,} | {len(tr)} steps/epoch", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=tr_cfg["learning_rate"], weight_decay=tr_cfg["weight_decay"])
    train_model_simple(model, tr, va, opt, device, num_epochs=tr_cfg["num_epochs"],
                       eval_freq=tr_cfg["eval_freq"], eval_iter=tr_cfg["eval_iter"],
                       start_context=text[:4], tokenizer=tok, grad_clip=tr_cfg["grad_clip"],
                       ckpt_path=str(out / "ckpt.pth"))
    print(f"학습 완료 -> {out}", flush=True)


def cmd_sample(o, repo, torch):
    from bpe import BPETokenizer
    from model import GPTModel
    from train import generate, load_checkpoint, text_to_token_ids, token_ids_to_text

    run = Path(o["out_dir"]) / o["run_name"]
    if not (run / "ckpt.pth").exists():
        raise ValueError(f"{run}에 학습 결과가 없습니다. 먼저 학습하세요.")
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    tok = BPETokenizer().load(run / "vocab.json")
    device = pick_device(torch, o.get("device", "auto"))
    model = GPTModel(cfg).to(device)
    load_checkpoint(model, None, str(run / "ckpt.pth"), device)
    model.eval()
    ids = text_to_token_ids(o["prompt"], tok).to(device)
    out = generate(model, ids, int(o["n_tokens"]), cfg["context_length"],
                   temperature=float(o["temperature"]), top_k=int(o["top_k"]) or None)
    print("[출력] " + token_ids_to_text(out, tok), flush=True)


def load_run(o, torch):
    """학습된 LM 실행 폴더에서 (폴더, config, tokenizer, device)를 읽는다."""
    from bpe import BPETokenizer
    run = Path(o["out_dir"]) / o["run_name"]
    if not (run / "ckpt.pth").exists():
        raise ValueError(f"{run}에 사전 학습 결과가 없습니다. 먼저 '학습'으로 언어 모델을 학습하세요.")
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
    return run, cfg, BPETokenizer().load(run / "vocab.json"), pick_device(torch, o.get("device", "auto"))


def cmd_finetune(o, repo, torch):
    """사전 학습한 LM을 감성 분류(긍정/부정)로 미세 튜닝한다. 결과: <실행 폴더>/clf.pth"""
    from torch.utils.data import DataLoader
    from finetune import (NSMCDataset, classify_review, load_sentiment_jsonl,
                          prepare_for_classification, train_classifier_simple)
    from model import GPTModel
    from train import load_checkpoint
    from utils import count_parameters, set_seed

    run, cfg, tok, device = load_run(o, torch)
    d = Path(o["data_dir"])
    paths = [Path(o.get("train_file") or d / "nsmc_sentiment_train.jsonl"),
             Path(o.get("val_file") or d / "nsmc_sentiment_val.jsonl")]  # {"text","label":0/1} jsonl
    for p in paths:
        if not p.exists():
            raise ValueError(f"{p}가 없습니다. 데이터 폴더에 감성 데이터(jsonl)가 필요합니다.")
    pad, ctx = tok.get_pad_id(), cfg["context_length"]
    tr_rows = load_sentiment_jsonl(paths[0], limit=int(o["n_train"]))
    va_rows = load_sentiment_jsonl(paths[1], limit=int(o["n_val"]))
    bs = int(o.get("batch_size") or 16)
    tr = DataLoader(NSMCDataset(tr_rows, tok, max_length=ctx, pad_token_id=pad), batch_size=bs, shuffle=True, drop_last=True)
    va = DataLoader(NSMCDataset(va_rows, tok, max_length=ctx, pad_token_id=pad), batch_size=64, shuffle=False)
    if len(tr) == 0 or len(va) == 0:
        raise ValueError("분류 데이터가 너무 적습니다. 학습/검증 수를 늘리거나 batch를 줄이세요.")

    set_seed(int(o.get("seed") or 42))
    backbone = GPTModel(cfg).to(device)
    load_checkpoint(backbone, None, str(run / "ckpt.pth"), device)
    model = prepare_for_classification(backbone, num_classes=2).to(device)
    print(f"device {device} | 학습 파라미터 {count_parameters(model):,} | {len(tr)} steps/epoch", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=float(o["lr"]), weight_decay=0.1)
    train_classifier_simple(model, tr, va, opt, device, num_epochs=int(o["epochs"]),
                            eval_freq=50, eval_iter=5, pad_token_id=pad)
    torch.save(model.state_dict(), run / "clf.pth")
    for r in va_rows[:5]:
        pred = classify_review(r["text"], model, tok, device, max_length=ctx, pad_token_id=pad)
        print(f"정답 {'긍정' if r['label'] else '부정'} | 예측 {pred} | {r['text'][:40]}", flush=True)
    print(f"분류 학습 완료 -> {run / 'clf.pth'}", flush=True)


def cmd_classify(o, repo, torch):
    from finetune import classify_review, prepare_for_classification
    from model import GPTModel

    run, cfg, tok, device = load_run(o, torch)
    if not (run / "clf.pth").exists():
        raise ValueError(f"{run}에 분류 모델(clf.pth)이 없습니다. 먼저 '분류 학습'을 실행하세요.")
    model = prepare_for_classification(GPTModel(cfg), num_classes=2)
    model.load_state_dict(torch.load(run / "clf.pth", map_location="cpu"))
    model.to(device)
    label = classify_review(o["text"], model, tok, device, max_length=cfg["context_length"], pad_token_id=tok.get_pad_id())
    print(f"[분류] {label} <- {o['text']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("cmd", choices=["devices", "train", "sample", "finetune", "classify"])
    ap.add_argument("--opts", default="{}")
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    sys.path.insert(0, str(repo / "src"))
    sys.stdout.reconfigure(encoding="utf-8")
    try:
        import torch
        o = json.loads(a.opts)
        {"devices": lambda: cmd_devices(torch), "train": lambda: cmd_train(o, repo, torch),
         "sample": lambda: cmd_sample(o, repo, torch), "finetune": lambda: cmd_finetune(o, repo, torch),
         "classify": lambda: cmd_classify(o, repo, torch)}[a.cmd]()
    except Exception as e:  # GUI 로그에 원인을 그대로 보여준다
        print(f"오류: {type(e).__name__}: {e}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
