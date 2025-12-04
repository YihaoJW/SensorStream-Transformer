import csv
import os
import tempfile
import time
from pathlib import Path
from typing import List, Dict, Optional, Sequence, Any


def _to_primitive(x: Any) -> Any:
    """Convert tensors/NumPy scalars/lists/dicts to plain Python types."""
    try:
        import numpy as np
        if isinstance(x, np.generic):
            return x.item()
    except Exception:
        pass
    try:
        import torch
        if isinstance(x, torch.Tensor):
            return x.item() if x.dim() == 0 else x.detach().cpu().numpy().tolist()
    except Exception:
        pass
    if isinstance(x, (list, tuple)):
        return [_to_primitive(v) for v in x]
    if isinstance(x, dict):
        return {k: _to_primitive(v) for k, v in x.items()}
    return x


def _infer_fieldnames(records: List[Dict], field_order: Optional[Sequence[str]]) -> List[str]:
    if field_order:
        return list(field_order)
    if not records:
        return []
    cols = list(records[0].keys())  # preserve insertion order of first record
    seen = set(cols)
    for r in records[1:]:
        for k in r.keys():
            if k not in seen:
                cols.append(k)
                seen.add(k)
    return cols


def save_result_stack_csv(
        result_stack: List[Dict],
        out_path,
        *,
        pandas_retries: int = 10,
        backoff_seconds: float = 0.5,
        field_order: Optional[Sequence[str]] = None,
        include_index: bool = False,  # True to mimic pandas default index column
) -> bool:
    """
    Save a list[dict] to CSV, preferring pandas; fall back to stdlib CSV if pandas fails.
    Returns True if pandas path succeeded, False if fallback used.
    """
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    # Fast path: try pandas with retries
    last_exc = None
    try:
        import pandas as pd  # may be partially broken on some nodes
        for i in range(max(0, pandas_retries)):
            try:
                df = pd.DataFrame(result_stack)
                df.to_csv(str(p), index=include_index)  # keep behavior explicit
                return True
            except Exception as e:
                last_exc = e
                # small linear backoff: 0.5s, 1.0s, ...
                time.sleep(backoff_seconds * (i + 1))
    except Exception as e:
        last_exc = e

    # Fallback: manual CSV (pandas-independent)
    fieldnames = _infer_fieldnames(result_stack, field_order)

    # Atomic write: write to temp then move into place
    with tempfile.NamedTemporaryFile('w', delete=False, dir=str(p.parent), newline='') as f:
        tmp = f.name
        w = csv.writer(f)
        if include_index:
            # Pandas-style index column with blank header
            w.writerow([""] + fieldnames)
            for idx, rec in enumerate(result_stack):
                row = [idx] + [_to_primitive(rec.get(k, "")) for k in fieldnames]
                w.writerow(row)
        else:
            w.writerow(fieldnames)
            for rec in result_stack:
                w.writerow([_to_primitive(rec.get(k, "")) for k in fieldnames])
    os.replace(tmp, p)
    print(f"[warn] pandas to_csv failed; wrote CSV via stdlib to {p}. Last error: {last_exc}")
    return False
