@echo off
chcp 65001 >nul
echo ========================================
echo   启动 NEPTUNE SENSE 鱼类知识问答系统
echo ========================================
echo.
echo 正在启动应用...
echo.

cd /d G:\LangChain
python web_interface.py

pause
