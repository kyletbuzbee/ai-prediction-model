python - <<'PY'
import json,collections
c=collections.Counter()
with open('enriched_east_tx_meta.jsonl') as fh:
    for line in fh:
        j=json.loads(line)
        lvl=j['provenance']['zhvi']['level']
        c[lvl]+=1
print(c)
PY
