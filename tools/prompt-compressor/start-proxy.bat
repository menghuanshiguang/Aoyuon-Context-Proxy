@echo off
cd /d %~dp0
python proxy.py --config config.json
