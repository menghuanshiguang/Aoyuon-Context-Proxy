@echo off
cd /d "%~dp0\.."
python -m aoyuon_proxy.proxy --config config.json
