
import json
from pathlib import Path

failures = []
for f in Path('data/results').glob('*.json'):
    data = json.load(open(f))
    if data.get('final_errors', 0) > 0:
        failures.append({
            'id': data['sample_id'],
            'errors': data['final_errors'],
            'categories': data['final_error_counts']
        })

for f in failures[:5]:
    print(f"{f['id']}: {f['errors']} errors - {f['categories']}")
