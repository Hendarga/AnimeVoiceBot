@echo off
chcp 65001 >nul
cd /d "%~dp0"

echo === Установка AnimeVoiceBot ===
where python >nul 2>nul
if errorlevel 1 (
    echo [ОШИБКА] Python не найден в PATH. Установите Python 3.11-3.14 (x64) с python.org.
    pause
    exit /b 1
)

if not exist ".venv" (
    echo [1/4] Создаю виртуальное окружение .venv...
    python -m venv .venv
)

echo [2/4] Обновляю pip и устанавливаю зависимости...
".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt

echo [3/4] Настраиваю локальные модели. Для Silero потребуется подтвердить условия лицензии...
".venv\Scripts\python.exe" setup_models.py
if errorlevel 1 (
    echo.
    echo [ОШИБКА] Установка моделей отменена или завершилась с ошибкой.
    echo Проверьте лицензии моделей и повторите setup_models.py при наличии необходимых прав.
    pause
    exit /b 1
)

if not exist ".env" (
    copy ".env.example" ".env" >nul
    echo [4/4] Создан файл .env из .env.example.
    echo ВАЖНО: Откройте .env и впишите свой USER_TOKEN и GEMINI_API_KEY перед запуском!
) else (
    echo [4/4] Файл .env уже существует.
)

echo.
echo Готово! Запускайте бота через run_admin.bat (откроется веб-админка).
pause
