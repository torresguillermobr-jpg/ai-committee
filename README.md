\# Comité de IA



Backend de orquestación multi-modelo que expone una API compatible con OpenAI para conectarse a Open WebUI. 3-4 competidores debaten en 3 rondas + Auditor + Motor. Persistencia en SQLite con WAL.



\## Requisitos

\- Python 3.12+

\- OpenRouter API key

\- Docker (opcional, para Open WebUI)



\## Instalación

```powershell

python -m venv .venv

.\\.venv\\Scripts\\Activate.ps1

pip install -r requirements.txt

## Ejecución
.\\.venv\\Scripts\\python.exe -m uvicorn app.main:app --host 0.0.0.0 --port 8080

## Variables de entorno (.env)
COMMITTEE\_API\_KEY=tu\_clave\_aqui

OPENROUTER\_API\_KEY=tu\_clave\_aqui

COMMITTEE\_PROFILE=dev

MAX\_SESSION\_COST\_USD=0.50

MAX\_ROUND\_INPUT\_TOKENS=6000 (recomiendo subirlo a 10000)

