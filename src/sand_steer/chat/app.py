"""Streamlit chat UI (optional extra [ui]); launch with `sand-chat`. All logic is in session.py."""
from __future__ import annotations

import argparse
import os
import sys


def _args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3-1.7b")
    ap.add_argument("--repo", default=None)
    ap.add_argument("--work-dir", default=None)
    ap.add_argument("--artifact", default=None)
    ap.add_argument("--engine", default="paged")
    ap.add_argument("--kv-cache", default="bf16")
    return ap.parse_args(sys.argv[1:])


def main():
    import streamlit as st
    from sand_steer import artifacts, paths, registry
    from sand_steer.chat.session import ChatSession
    from sand_steer.sand import engines, runner
    a = _args()
    st.set_page_config(page_title="SAND chat")
    st.title("SAND chat")
    if "session" not in st.session_state:
        st.sidebar.header("Session settings (fixed once started)")
        use_sand = st.sidebar.toggle("Enable SAND (live Algorithm 1)", value=True)
        thinking = st.sidebar.toggle("Thinking on (only without SAND)", value=False, disabled=use_sand)
        engine = st.sidebar.selectbox("Engine", engines.ENGINES, index=engines.ENGINES.index(a.engine))
        kv_cache = st.sidebar.selectbox("KV cache", engines.KV_CACHES, index=engines.KV_CACHES.index(a.kv_cache))
        if st.sidebar.button("Start session"):
            work = paths.work_dir(a.work_dir)
            repo = a.repo or registry.get(a.model).repo
            try:
                engines.check_supported(registry.get(a.model).family, engine, kv_cache)
            except SystemExit as ex:
                st.error(str(ex))
                st.stop()
            nudge = None
            if use_sand:
                nudge = artifacts.load_nudge(a.artifact or os.path.join(work, paths.ARTIFACTS, a.model, "sand_pick"),
                                             a.model)
            with st.spinner("loading model"):
                setup = runner.load_setup(a.model, repo)
            import think_steer as TS

            def render_conv(msgs, thinking_on):
                with TS.prompt_mode(setup.b, thinking_on):
                    return list(setup.b.chat_tokens(msgs))
            # one question at a time: SAND's three rows (live mode, Algorithm 1), memory-fit KV budget
            st.session_state.session = ChatSession(setup, render_conv, use_sand, nudge,
                                                   engines.EngineOpts(engine=engine, kv_cache=kv_cache, model=a.model,
                                                                      rows=3),
                                                   plain_thinking=thinking)
            st.rerun()
        st.info("Choose the settings in the sidebar, then start the session.")
        return
    S = st.session_state.session
    st.sidebar.write(f"SAND: {'on (live mode)' if S.sand else 'off'} (fixed for this session)")
    st.sidebar.write(f"Engine: {S.opts.label()}")
    for m in S.history:
        st.chat_message(m["role"]).write(m["content"])
    q = st.chat_input("Ask a question")
    if q:
        st.chat_message("user").write(q)
        with st.spinner("decoding"):
            r = S.ask(q)
        st.chat_message("assistant").write(r["answer"])
        st.caption(f"route: {r['route']}" + (f", drafts {r.get('drafts')}" if S.sand else ""))


main()
