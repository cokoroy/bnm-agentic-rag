# Start the app on this computer only, at http://localhost:8599
Set-Location $PSScriptRoot
uv run streamlit run app.py --server.address localhost --server.port 8599
