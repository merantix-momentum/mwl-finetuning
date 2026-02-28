"""Workflow module.

Store registrations are triggered by run.workflows.conf, which is
imported explicitly in exec.py after setup_env() has configured the
environment. Do NOT add eager imports here — they would run before
HF_HOME and other env vars are set.
"""
