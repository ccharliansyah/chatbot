"""Create the Jaya Jaya Institut dashboard in an initialized Metabase instance."""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class MetabaseClient:
    def __init__(self, base_url: str, email: str, password: str) -> None:
        self.base_url = base_url.rstrip("/")
        session = self.request(
            "POST", "/api/session", {"username": email, "password": password}, authenticate=False
        )
        self.session_id = session["id"]

    def request(self, method: str, path: str, payload=None, authenticate: bool = True):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if authenticate and hasattr(self, "session_id"):
            headers["X-Metabase-Session"] = self.session_id
        request = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read().decode("utf-8")
                return json.loads(body) if body else None
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"Metabase {method} {path} failed ({error.code}): {body}") from error


def native_query(database_id: int, sql: str) -> dict:
    return {
        "database": database_id,
        "type": "native",
        "native": {"query": sql.strip(), "template-tags": {}},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:3030")
    parser.add_argument("--email", default="root@mail.com")
    parser.add_argument("--password", default=os.environ.get("METABASE_PASSWORD"))
    parser.add_argument("--database-id", type=int, default=2)
    args = parser.parse_args()
    if not args.password:
        parser.error("set METABASE_PASSWORD or provide --password")

    client = MetabaseClient(args.url, args.email, args.password)
    dashboard = client.request(
        "POST",
        "/api/dashboard",
        {
            "name": "Jaya Jaya Institut - Student Success Monitor",
            "description": (
                "Dashboard operasional untuk memantau outcome akademik dan menentukan "
                "prioritas intervensi dropout."
            ),
            "parameters": [],
        },
    )

    card_specs = [
        {
            "name": "Total Mahasiswa",
            "display": "scalar",
            "sql": 'SELECT COUNT(*) AS "Total Mahasiswa" FROM student_performance',
            "settings": {"scalar.switch_positive_negative": False},
            "layout": (0, 0, 6, 3),
        },
        {
            "name": "Dropout Rate",
            "display": "scalar",
            "sql": (
                'SELECT ROUND(100.0 * AVG("Dropout flag"), 1) AS "Dropout Rate (%)" '
                "FROM student_performance"
            ),
            "settings": {"scalar.suffix": "%"},
            "layout": (6, 0, 6, 3),
        },
        {
            "name": "Graduation Rate",
            "display": "scalar",
            "sql": (
                'SELECT ROUND(100.0 * AVG(CASE WHEN Target = \'Graduate\' THEN 1.0 ELSE 0 END), 1) '
                'AS "Graduation Rate (%)" FROM student_performance'
            ),
            "settings": {"scalar.suffix": "%"},
            "layout": (12, 0, 6, 3),
        },
        {
            "name": "Approval Semester 1",
            "display": "scalar",
            "sql": (
                'SELECT ROUND(100.0 * AVG("1st sem approval rate"), 1) '
                'AS "Approval Semester 1 (%)" FROM student_performance'
            ),
            "settings": {"scalar.suffix": "%"},
            "layout": (18, 0, 6, 3),
        },
        {
            "name": "Komposisi Status Mahasiswa",
            "display": "pie",
            "sql": (
                'SELECT Target AS "Status", COUNT(*) AS "Mahasiswa" '
                'FROM student_performance GROUP BY Target ORDER BY "Mahasiswa" DESC'
            ),
            "settings": {"pie.dimension": "Status", "pie.metric": "Mahasiswa"},
            "layout": (0, 3, 10, 8),
        },
        {
            "name": "Program Studi dengan Dropout Tertinggi",
            "display": "bar",
            "sql": (
                'SELECT "Course name" AS "Program Studi", '
                'ROUND(100.0 * AVG("Dropout flag"), 1) AS "Dropout Rate (%)", '
                'COUNT(*) AS "Mahasiswa" FROM student_performance '
                'GROUP BY "Course name" HAVING COUNT(*) >= 20 '
                'ORDER BY "Dropout Rate (%)" DESC LIMIT 10'
            ),
            "settings": {
                "graph.dimensions": ["Program Studi"],
                "graph.metrics": ["Dropout Rate (%)"],
                "graph.show_values": True,
            },
            "layout": (10, 3, 14, 8),
        },
        {
            "name": "Dropout menurut Risiko Finansial",
            "display": "bar",
            "sql": (
                'SELECT "Financial risk" AS "Risiko Finansial", '
                'ROUND(100.0 * AVG("Dropout flag"), 1) AS "Dropout Rate (%)", '
                'COUNT(*) AS "Mahasiswa" FROM student_performance '
                'GROUP BY "Financial risk" ORDER BY "Dropout Rate (%)" DESC'
            ),
            "settings": {
                "graph.dimensions": ["Risiko Finansial"],
                "graph.metrics": ["Dropout Rate (%)"],
                "graph.show_values": True,
            },
            "layout": (0, 11, 12, 7),
        },
        {
            "name": "Approval Semester 1 menurut Status",
            "display": "bar",
            "sql": (
                'SELECT Target AS "Status", '
                'ROUND(100.0 * AVG("1st sem approval rate"), 1) AS "Approval Rate (%)" '
                'FROM student_performance GROUP BY Target ORDER BY "Approval Rate (%)" DESC'
            ),
            "settings": {
                "graph.dimensions": ["Status"],
                "graph.metrics": ["Approval Rate (%)"],
                "graph.show_values": True,
            },
            "layout": (12, 11, 12, 7),
        },
    ]

    cards = []
    dashcards = []
    for index, spec in enumerate(card_specs, start=1):
        card = client.request(
            "POST",
            "/api/card",
            {
                "name": spec["name"],
                "description": "Jaya Jaya Institut student performance dashboard",
                "dataset_query": native_query(args.database_id, spec["sql"]),
                "display": spec["display"],
                "visualization_settings": spec["settings"],
                "collection_id": None,
                "type": "question",
            },
        )
        col, row, size_x, size_y = spec["layout"]
        cards.append({"id": card["id"], "name": card["name"]})
        dashcards.append(
            {
                "id": -index,
                "card_id": card["id"],
                "row": row,
                "col": col,
                "size_x": size_x,
                "size_y": size_y,
                "parameter_mappings": [],
                "visualization_settings": {},
                "series": [],
            }
        )

    client.request(
        "PUT",
        f"/api/dashboard/{dashboard['id']}/cards",
        {"cards": dashcards},
    )

    manifest = {
        "metabase_url": args.url,
        "dashboard_id": dashboard["id"],
        "dashboard_name": dashboard["name"],
        "database_id": args.database_id,
        "cards": cards,
    }
    output = ROOT / "metabase_dashboard_manifest.json"
    output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
