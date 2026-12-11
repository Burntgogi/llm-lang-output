"""CLI for llm-lang-output: compile, verify, and run OpenAI routing proxy."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import sys
from .manifest import OperatorTableRegistry, compile_profile_bundle
from .proxy import ProxyConfig, create_proxy_server
from .tokenizers import load_gguf_tokenizer, load_hf_tokenizer, load_strata_pack


def _cmd_compile(args: argparse.Namespace) -> int:
    tool_pair = tuple(args.tool_pair.split(",", 1)) if args.tool_pair else None
    eos = [int(x) for x in args.eos_ids.split(",") if x.strip()] if args.eos_ids else None
    if args.gguf:
        qv = load_gguf_tokenizer(args.gguf, explicit_eos_ids=eos, tool_pair=tool_pair)
    elif args.hf_tokenizer:
        qv = load_hf_tokenizer(args.hf_tokenizer, tokenizer_config_path=args.hf_config, explicit_eos_ids=eos, tool_pair=tool_pair)
    elif args.strata_tiktoken and args.strata_config:
        qv = load_strata_pack(args.strata_tiktoken, args.strata_config, vocab_size=args.vocab_size, tool_pair=tool_pair)
    else:
        raise SystemExit("Provide one of --gguf, --hf-tokenizer, or (--strata-tiktoken + --strata-config)")
    profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    manifest = compile_profile_bundle(qv, args.out, profiles)
    print(json.dumps({
        "out": str(Path(args.out).resolve()),
        "decoder_kind": manifest.decoder_kind,
        "vocab_size": manifest.vocab_size,
        "eos_ids": manifest.eos_ids,
        "tool_open_id": manifest.tool_open_id,
        "tool_close_id": manifest.tool_close_id,
        "profiles": list(manifest.tables.keys()),
    }, indent=2))
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    reg = OperatorTableRegistry(args.tables)
    for prof in sorted(reg.available_profiles):
        eng = reg.get(prof)
        print(f"OK {prof:18s} vocab={eng.vocab_size} roots={eng.num_roots} states={eng.num_states} bytes={eng.runtime_bytes}")
    return 0


def _cmd_proxy(args: argparse.Namespace) -> int:
    reg = OperatorTableRegistry(args.tables)
    sglang_str = None
    if args.backend == "sglang":
        from .adapters.sglang.processor import SGLangLangPolicyProcessor
        sglang_str = SGLangLangPolicyProcessor.to_str()
    cfg = ProxyConfig(
        backend=args.backend,
        upstream_url=args.upstream,
        registry=reg,
        default_profile=args.default_profile,
        mthr_delta=args.mthr,
        mthr_margin=args.margin,
        sglang_processor_str=sglang_str,
        client_api_key=args.client_api_key,
        max_request_bytes=args.max_request_bytes,
        request_timeout_s=args.request_timeout_s,
        max_concurrent_requests=args.max_concurrent_requests,
    )
    srv = create_proxy_server(args.host, args.port, cfg)
    print(f"llm-lang-output proxy listening on http://{args.host}:{args.port} -> {args.backend} ({args.upstream})", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="llm-lang-output")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("compile", help="Compile .q4lp tables + trusted manifest.json from GGUF / HF / Strata")
    c.add_argument("--gguf", type=str)
    c.add_argument("--hf-tokenizer", type=str)
    c.add_argument("--hf-config", type=str)
    c.add_argument("--strata-tiktoken", type=str)
    c.add_argument("--strata-config", type=str)
    c.add_argument("--vocab-size", type=int, default=248320)
    c.add_argument("--eos-ids", type=str, default="")
    c.add_argument("--tool-pair", type=str, default="")
    c.add_argument("--profiles", type=str, default="ko,ko-cjk,en,ru,ja,zh-Hans,zh-Hant")
    c.add_argument("--out", type=str, required=True)
    c.set_defaults(func=_cmd_compile)

    v = sub.add_parser("verify", help="Verify manifest.json and SHA-256 digests of compiled tables")
    v.add_argument("--tables", type=str, required=True)
    v.set_defaults(func=_cmd_verify)

    p = sub.add_parser("proxy", help="Run OpenAI-compatible routing + VisibleStreamGuard proxy")
    p.add_argument("--backend", choices=("llama_cpp", "vllm", "sglang"), required=True)
    p.add_argument("--upstream", type=str, required=True)
    p.add_argument("--tables", type=str, required=True)
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=18095)
    p.add_argument("--default-profile", type=str, default=None)
    p.add_argument("--mthr", type=float, default=2.0)
    p.add_argument("--margin", type=float, default=0.5)
    p.add_argument("--client-api-key", default=os.environ.get("LLM_LANG_OUTPUT_CLIENT_API_KEY"),
                   help="Bearer token for client requests (defaults to LLM_LANG_OUTPUT_CLIENT_API_KEY)")
    p.add_argument("--max-request-bytes", type=int, default=ProxyConfig.max_request_bytes,
                   help="Maximum incoming request body size in bytes (default: %(default)s)")
    p.add_argument("--request-timeout-s", type=float, default=ProxyConfig.request_timeout_s,
                   help="Client socket timeout in seconds (default: %(default)s)")
    p.add_argument("--max-concurrent-requests", type=int, default=ProxyConfig.max_concurrent_requests,
                   help="Maximum simultaneous client connections (default: %(default)s)")
    p.set_defaults(func=_cmd_proxy)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
