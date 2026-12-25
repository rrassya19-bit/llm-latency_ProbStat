# Local setup (Windows PowerShell)

Run these commands from the project directory:

```powershell
Set-Location C:\Users\LEGION\Downloads\ProbabilitasStatistika\llm-latency
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create `.env` yourself in this folder with `GEMINI_API_KEY=` and `GROQ_API_KEY=` lines. Never share its contents. Preflight lists models only; it makes no generation requests:

```powershell
python .\preflight.py
```

Before collection, fill all four limit placeholders in `config.yaml` from your account limits. Then run one command at a time:

```powershell
python .\collect.py --smoke-test
python .\collect.py --pilot
python .\collect.py --session 1 --network-note "home Wi-Fi" --vpn no
```

Use a new session number for each later session, such as `--session 2`. Collection commands make real API calls and append to `data/raw`; do not run them until the code and config have been reviewed. Run unit tests separately with `python -m pytest -q`; these tests use MOCKS only and make no network requests.

Python 3.12 or 3.13 is supported by the pinned dependencies. Python 3.14 is outside this setup target.
