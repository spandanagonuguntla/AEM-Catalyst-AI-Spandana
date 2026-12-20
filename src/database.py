
"""
AEM-Catalyst AI
Experimental Database and Campaign Management

SQLite-based storage for synthetic electrocatalyst
experiments, scientific results and campaign metadata.

All electrochemical data are simulated.
"""

import argparse
import hashlib
import json
import re
import sqlite3

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


DATABASE_PATH = Path("data/aem_catalyst.db")
RESULTS_PATH = Path("results")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def connect_database(db_path=DATABASE_PATH):

    db_path = Path(db_path)

    db_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    connection = sqlite3.connect(
        db_path,
        timeout=30,
    )

    connection.row_factory = sqlite3.Row

    connection.execute(
        "PRAGMA foreign_keys = ON"
    )

    return connection


def initialize_database(connection):

    connection.executescript("""
        CREATE TABLE IF NOT EXISTS campaigns (
            campaign_id INTEGER PRIMARY KEY,
            campaign_name TEXT NOT NULL UNIQUE,
            description TEXT,
            data_origin TEXT NOT NULL
                DEFAULT 'synthetic',
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS artifacts (
            artifact_id INTEGER PRIMARY KEY,
            campaign_id INTEGER NOT NULL,
            source_path TEXT NOT NULL UNIQUE,
            table_name TEXT NOT NULL UNIQUE,
            row_count INTEGER NOT NULL,
            column_count INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            imported_at TEXT NOT NULL,
            FOREIGN KEY (campaign_id)
                REFERENCES campaigns(campaign_id)
        );

        CREATE TABLE IF NOT EXISTS experiment_log (
            experiment_id INTEGER PRIMARY KEY,
            campaign_id INTEGER NOT NULL,
            candidate_id TEXT NOT NULL,
            experiment_number INTEGER NOT NULL,
            strategy TEXT NOT NULL,
            seed INTEGER,
            inputs_json TEXT NOT NULL,
            responses_json TEXT NOT NULL,
            data_origin TEXT NOT NULL
                DEFAULT 'synthetic',
            recorded_at TEXT NOT NULL,
            FOREIGN KEY (campaign_id)
                REFERENCES campaigns(campaign_id),
            UNIQUE (
                campaign_id,
                experiment_number
            )
        );

        CREATE INDEX IF NOT EXISTS
            idx_experiment_candidate
        ON experiment_log(candidate_id);

        CREATE INDEX IF NOT EXISTS
            idx_experiment_campaign
        ON experiment_log(campaign_id);

        CREATE TABLE IF NOT EXISTS import_history (
            import_id INTEGER PRIMARY KEY,
            source_path TEXT NOT NULL,
            status TEXT NOT NULL,
            message TEXT,
            imported_at TEXT NOT NULL
        );
    """)

    connection.commit()


def register_campaign(
    connection,
    name,
    description="",
):

    timestamp = utc_now()

    connection.execute("""
        INSERT INTO campaigns (
            campaign_name,
            description,
            data_origin,
            created_at,
            updated_at
        )
        VALUES (?, ?, 'synthetic', ?, ?)

        ON CONFLICT(campaign_name)
        DO UPDATE SET
            updated_at = excluded.updated_at
    """, (
        name,
        description,
        timestamp,
        timestamp,
    ))

    row = connection.execute("""
        SELECT campaign_id
        FROM campaigns
        WHERE campaign_name = ?
    """, (name,)).fetchone()

    return int(row["campaign_id"])


def file_hash(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def safe_identifier(value):

    name = re.sub(
        r"[^a-zA-Z0-9_]",
        "_",
        str(value),
    ).lower()

    if not name or name[0].isdigit():
        name = "t_" + name

    return name


def make_table_name(relative_path):

    relative_path = Path(relative_path)

    name = safe_identifier(
        "_".join(
            relative_path.with_suffix("").parts
        )
    )

    suffix = hashlib.sha256(
        relative_path.as_posix().encode()
    ).hexdigest()[:8]

    return f"result_{name}_{suffix}"


def quote_identifier(value):

    return '"' + value.replace('"', '""') + '"'


def import_csv(
    connection,
    csv_path,
    results_root=RESULTS_PATH,
):

    csv_path = Path(csv_path)

    relative_path = csv_path.relative_to(
        results_root
    )

    source = relative_path.as_posix()

    checksum = file_hash(csv_path)

    existing = connection.execute("""
        SELECT sha256
        FROM artifacts
        WHERE source_path = ?
    """, (source,)).fetchone()

    if existing and existing["sha256"] == checksum:

        return {
            "source": source,
            "status": "unchanged",
        }

    df = pd.read_csv(csv_path)

    table_name = make_table_name(relative_path)

    campaign_name = (
        relative_path.parts[0]
        if len(relative_path.parts) > 1
        else "general_results"
    )

    # Create unique, SQL-compatible column names.

    used_columns = set()
    clean_columns = []

    for column in df.columns:

        base = safe_identifier(column)
        name = base
        counter = 2

        while name in used_columns:

            name = f"{base}_{counter}"
            counter += 1

        used_columns.add(name)
        clean_columns.append(name)

    df.columns = clean_columns

    # Store scientific results and metadata
    # within a single database transaction.

    with connection:

        campaign_id = register_campaign(
            connection,
            campaign_name,
            description=(
                f"Synthetic scientific results: "
                f"{campaign_name}"
            ),
        )

        table = quote_identifier(table_name)

        connection.execute(
            f"DROP TABLE IF EXISTS {table}"
        )

        definitions = []

        for column in df.columns:

            dtype = df[column].dtype

            if pd.api.types.is_integer_dtype(dtype):
                sql_type = "INTEGER"

            elif pd.api.types.is_numeric_dtype(dtype):
                sql_type = "REAL"

            else:
                sql_type = "TEXT"

            definitions.append(
                f"{quote_identifier(column)} "
                f"{sql_type}"
            )

        connection.execute(
            f"CREATE TABLE {table} "
            f"({', '.join(definitions)})"
        )

        columns = ", ".join(
            quote_identifier(c)
            for c in df.columns
        )

        placeholders = ", ".join(
            "?" for _ in df.columns
        )

        clean_df = df.astype(object).where(
            pd.notna(df),
            None,
        )

        connection.executemany(
            f"INSERT INTO {table} "
            f"({columns}) VALUES ({placeholders})",
            clean_df.itertuples(
                index=False,
                name=None,
            ),
        )

        connection.execute("""
            INSERT INTO artifacts (
                campaign_id,
                source_path,
                table_name,
                row_count,
                column_count,
                sha256,
                imported_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)

            ON CONFLICT(source_path)
            DO UPDATE SET
                row_count = excluded.row_count,
                column_count = excluded.column_count,
                sha256 = excluded.sha256,
                imported_at = excluded.imported_at
        """, (
            campaign_id,
            source,
            table_name,
            len(df),
            len(df.columns),
            checksum,
            utc_now(),
        ))

        connection.execute("""
            INSERT INTO import_history (
                source_path,
                status,
                message,
                imported_at
            )
            VALUES (?, ?, ?, ?)
        """, (
            source,
            "success",
            f"Imported {len(df)} rows",
            utc_now(),
        ))

    return {
        "source": source,
        "status": "imported",
        "rows": len(df),
        "table": table_name,
    }


def import_all_results(
    connection,
    results_root=RESULTS_PATH,
):

    results_root = Path(results_root)

    if not results_root.exists():

        raise FileNotFoundError(
            f"Results directory not found: "
            f"{results_root}"
        )

    csv_files = sorted(
        results_root.rglob("*.csv")
    )

    records = []

    for path in csv_files:

        try:

            result = import_csv(
                connection,
                path,
                results_root,
            )

            records.append(result)

            print(
                f"[{result['status'].upper()}] "
                f"{result['source']}"
            )

        except Exception as error:

            records.append({
                "source": str(path),
                "status": "failed",
                "error": str(error),
            })

            with connection:

                connection.execute("""
                    INSERT INTO import_history (
                        source_path,
                        status,
                        message,
                        imported_at
                    )
                    VALUES (?, ?, ?, ?)
                """, (
                    str(path),
                    "failed",
                    str(error),
                    utc_now(),
                ))

            print(
                f"[FAILED] {path}: {error}"
            )

    return pd.DataFrame(records)


def record_experiment(
    connection,
    campaign_name,
    candidate_id,
    experiment_number,
    strategy,
    inputs,
    responses,
    seed=None,
):

    with connection:

        campaign_id = register_campaign(
            connection,
            campaign_name,
        )

        connection.execute("""
            INSERT INTO experiment_log (
                campaign_id,
                candidate_id,
                experiment_number,
                strategy,
                seed,
                inputs_json,
                responses_json,
                data_origin,
                recorded_at
            )
            VALUES (
                ?, ?, ?, ?, ?, ?, ?,
                'synthetic', ?
            )
        """, (
            campaign_id,
            str(candidate_id),
            int(experiment_number),
            strategy,
            seed,
            json.dumps(inputs, allow_nan=False),
            json.dumps(responses, allow_nan=False),
            utc_now(),
        ))


def get_campaigns(connection):

    return pd.read_sql_query("""
        SELECT
            c.campaign_id,
            c.campaign_name,
            c.data_origin,
            COUNT(a.artifact_id) AS artifacts,
            COALESCE(
                SUM(a.row_count), 0
            ) AS stored_rows,
            c.updated_at
        FROM campaigns c
        LEFT JOIN artifacts a
            ON c.campaign_id = a.campaign_id
        GROUP BY c.campaign_id
        ORDER BY c.campaign_name
    """, connection)


def get_artifacts(connection):

    return pd.read_sql_query("""
        SELECT
            a.artifact_id,
            c.campaign_name,
            a.source_path,
            a.table_name,
            a.row_count,
            a.column_count,
            a.imported_at
        FROM artifacts a
        JOIN campaigns c
            ON a.campaign_id = c.campaign_id
        ORDER BY
            c.campaign_name,
            a.source_path
    """, connection)


def load_artifact(connection, source_path):

    row = connection.execute("""
        SELECT table_name
        FROM artifacts
        WHERE source_path = ?
    """, (source_path,)).fetchone()

    if row is None:

        raise KeyError(
            f"Artifact not found: {source_path}"
        )

    table = quote_identifier(
        row["table_name"]
    )

    return pd.read_sql_query(
        f"SELECT * FROM {table}",
        connection,
    )


def get_experiment_log(connection):

    return pd.read_sql_query("""
        SELECT
            e.*,
            c.campaign_name
        FROM experiment_log e
        JOIN campaigns c
            ON e.campaign_id = c.campaign_id
        ORDER BY
            c.campaign_name,
            e.experiment_number
    """, connection)


def verify_database(connection):

    integrity = connection.execute(
        "PRAGMA integrity_check"
    ).fetchone()[0]

    foreign_key_errors = connection.execute(
        "PRAGMA foreign_key_check"
    ).fetchall()

    artifacts = get_artifacts(connection)

    mismatches = []

    for _, row in artifacts.iterrows():

        table = quote_identifier(
            row["table_name"]
        )

        actual_count = connection.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        if actual_count != row["row_count"]:

            mismatches.append(
                row["source_path"]
            )

    return {
        "integrity_check": integrity,
        "foreign_key_errors": len(
            foreign_key_errors
        ),
        "row_count_mismatches": len(
            mismatches
        ),
        "verified_artifacts": len(
            artifacts
        ),
    }


def export_database_summary(
    connection,
    output="results/database",
):

    output = Path(output)

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    campaigns = get_campaigns(connection)
    artifacts = get_artifacts(connection)

    campaigns.to_csv(
        output / "campaign_registry.csv",
        index=False,
    )

    artifacts.to_csv(
        output / "artifact_registry.csv",
        index=False,
    )

    verification = verify_database(
        connection
    )

    pd.DataFrame([verification]).to_csv(
        output / "database_verification.csv",
        index=False,
    )

    return campaigns, artifacts, verification


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--db",
        default=str(DATABASE_PATH),
    )

    parser.add_argument(
        "--results",
        default=str(RESULTS_PATH),
    )

    args = parser.parse_args()

    connection = connect_database(args.db)

    try:

        initialize_database(connection)

        print("\nAEM-Catalyst AI")
        print("Experimental Database")
        print("-" * 60)

        print(f"Database: {args.db}")

        print("\nImporting scientific results...")

        imports = import_all_results(
            connection,
            args.results,
        )

        campaigns = get_campaigns(connection)
        artifacts = get_artifacts(connection)

        verification = verify_database(
            connection
        )

        print("\nCampaign Registry")
        print("-" * 60)

        print(
            campaigns[
                [
                    "campaign_name",
                    "artifacts",
                    "stored_rows",
                ]
            ].to_string(index=False)
        )

        print("\nDatabase Summary")
        print("-" * 60)

        print(
            f"Registered result groups: "
            f"{len(campaigns)}"
        )

        print(
            f"Scientific artifacts: "
            f"{len(artifacts)}"
        )

        print(
            f"Total stored rows: "
            f"{artifacts['row_count'].sum()}"
        )

        if not imports.empty:

            print(
                "\nImport status:\n",
                imports["status"]
                .value_counts()
                .to_string(),
            )

        print("\nDatabase Verification")

        for key, value in verification.items():

            print(f"{key}: {value}")

        # Export outside the results directory
        # to avoid importing database summaries
        # back into the database on later runs.

        export_database_summary(
            connection,
            output="data/database_reports",
        )

        print(
            "\nDatabase reports saved to "
            "data/database_reports/"
        )

        print(
            "\nDatabase processing completed."
        )

    finally:

        connection.close()


if __name__ == "__main__":

    main()
