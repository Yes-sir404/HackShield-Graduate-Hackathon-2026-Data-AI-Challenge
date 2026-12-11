"""Read-only parser for the synthetic contract clauses."""

import re
from pathlib import Path

from vericlaim.decision.models import ContractClause


def parse_contract_clauses(path: Path | str) -> dict[str, ContractClause]:
    contract_path = Path(path)
    text = contract_path.read_text(encoding="utf-8")
    pattern = re.compile(r"^## Clause (C-\d+) - (?P<title>[^\n]+)\n\n", re.MULTILINE)
    matches = list(pattern.finditer(text))
    clauses: dict[str, ContractClause] = {}
    for index, match in enumerate(matches):
        body_start = match.end()
        body_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        clause = ContractClause(
            clause_id=match.group(1),
            title=match.group("title").strip(),
            text=body,
        )
        clauses[clause.clause_id] = clause
    if not clauses:
        raise ValueError("No contract clauses found.")
    return clauses
