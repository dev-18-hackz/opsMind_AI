# OpsMind

Retrieval-augmented assistant that answers questions from internal policy documents
and shows the exact source passages behind each answer.

Status: early development.

## Development setup (Windows)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]" -c constraints.txt
pytest
```

`constraints.txt` pins the exact library versions OpsMind is tested and measured with.
`pytest` fails if the installed versions differ from it; reinstall with the command above.
