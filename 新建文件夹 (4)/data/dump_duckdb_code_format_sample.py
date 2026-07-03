#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from pathlib import Path

import duckdb
import pandas as pd


PREFERRED_TABLES = [
    "stock_daily_mainboard",
    "stock_daily",
    "daily",
    "daily_bar",
    "bars_daily",
    "ashare_daily",
]

CODE_COLUMNS = ["symbol", "code", "ts_code", "ticker", "sec_code"]
MARKET_COLUMNS = ["market", "exchange", "market_code"]
DATE_COLUMNS = ["date", "trade_date", "datetime", "dt"]


def list_tables(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    try:
        return con.execute("SHOW TABLES").df()
    except Exception:
        return con.execute(
            """
            SELECT table_schema, table_name
            FROM information_schema.tables
            WHERE table_type='BASE TABLE'
            ORDER BY table_schema, table_name
            """
        ).df()


def get_columns(con: duckdb.DuckDBPyConnection, table_name: str) -> pd.DataFrame:
    return con.execute(f"DESCRIBE {table_name}").df()


def pick_existing(columns: list[str], candidates: list[str]) -> str | None:
    lower_map = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_map:
            return lower_map[cand.lower()]
    return None


def find_candidate_tables(con: duckdb.DuckDBPyConnection) -> list[dict]:
    tables_df = list_tables(con)
    table_names = []
    if "name" in tables_df.columns:
        table_names = tables_df["name"].astype(str).tolist()
    elif "table_name" in tables_df.columns:
        table_names = tables_df["table_name"].astype(str).tolist()

    ranked = []
    seen = set()

    for t in PREFERRED_TABLES + table_names:
        if t in seen:
            continue
        seen.add(t)
        try:
            cols_df = get_columns(con, t)
            cols = cols_df["column_name"].astype(str).tolist()
            code_col = pick_existing(cols, CODE_COLUMNS)
            date_col = pick_existing(cols, DATE_COLUMNS)
            market_col = pick_existing(cols, MARKET_COLUMNS)
            if code_col:
                ranked.append({
                    "table_name": t,
                    "columns": cols,
                    "code_col": code_col,
                    "date_col": date_col,
                    "market_col": market_col,
                })
        except Exception:
            continue
    return ranked


def sample_code_values(
    con: duckdb.DuckDBPyConnection,
    table_name: str,
    code_col: str,
    market_col: str | None,
    date_col: str | None,
    sample_rows: int = 200,
) -> pd.DataFrame:
    select_cols = [f'"{code_col}" AS code_value']
    if market_col:
        select_cols.append(f'"{market_col}" AS market_value')
    if date_col:
        select_cols.append(f'"{date_col}" AS date_value')

    select_expr = ", ".join(select_cols)

    # 优先看包含 000001 / SH / SZ / sh000001 这些特征的值
    query_priority = f"""
    SELECT {select_expr}
    FROM "{table_name}"
    WHERE CAST("{code_col}" AS VARCHAR) ILIKE '%000001%'
       OR CAST("{code_col}" AS VARCHAR) ILIKE '%SH%'
       OR CAST("{code_col}" AS VARCHAR) ILIKE '%SZ%'
    ORDER BY {f'"{date_col}" DESC' if date_col else "1"}
    LIMIT {int(sample_rows)}
    """
    try:
        df = con.execute(query_priority).df()
        if len(df):
            return df
    except Exception:
        pass

    query_fallback = f"""
    SELECT {select_expr}
    FROM "{table_name}"
    ORDER BY {f'"{date_col}" DESC' if date_col else "1"}
    LIMIT {int(sample_rows)}
    """
    return con.execute(query_fallback).df()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="查询 DuckDB 中股票代码的存储形式，帮助判断 sh000001 / 000001.SH / code+market 等实际口径。"
    )
    parser.add_argument("--db_path", required=True, help="DuckDB 文件路径")
    parser.add_argument(
        "--out_csv",
        default="duckdb_code_format_sample.csv",
        help="导出的 CSV 文件路径",
    )
    parser.add_argument(
        "--out_json",
        default="duckdb_code_format_diag.json",
        help="导出的诊断 JSON 文件路径",
    )
    parser.add_argument(
        "--rows",
        type=int,
        default=200,
        help="每张候选表采样多少行，默认 200",
    )
    args = parser.parse_args()

    db_path = Path(args.db_path)
    out_csv = Path(args.out_csv)
    out_json = Path(args.out_json)

    if out_csv.exists() and out_csv.is_dir():
        out_csv = out_csv / "duckdb_code_format_sample.csv"
    if out_json.exists() and out_json.is_dir():
        out_json = out_json / "duckdb_code_format_diag.json"

    if out_csv.suffix.lower() != ".csv":
        out_csv = out_csv.with_suffix(".csv")
    if out_json.suffix.lower() != ".json":
        out_json = out_json.with_suffix(".json")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    if not db_path.exists():
        raise FileNotFoundError(f"DuckDB 文件不存在: {db_path}")

    con = duckdb.connect(str(db_path), read_only=True)
    try:
        candidates = find_candidate_tables(con)
        if not candidates:
            raise RuntimeError("没有找到包含代码列的候选表。")

        all_samples = []
        diag = {
            "db_path": str(db_path),
            "candidate_tables": [],
        }

        for item in candidates:
            table_name = item["table_name"]
            code_col = item["code_col"]
            market_col = item["market_col"]
            date_col = item["date_col"]

            try:
                df = sample_code_values(
                    con=con,
                    table_name=table_name,
                    code_col=code_col,
                    market_col=market_col,
                    date_col=date_col,
                    sample_rows=args.rows,
                )
                if len(df):
                    df.insert(0, "table_name", table_name)
                    df.insert(1, "code_col", code_col)
                    df.insert(2, "market_col", market_col if market_col else "")
                    df.insert(3, "date_col", date_col if date_col else "")
                    all_samples.append(df)

                diag["candidate_tables"].append({
                    "table_name": table_name,
                    "code_col": code_col,
                    "market_col": market_col,
                    "date_col": date_col,
                    "columns": item["columns"],
                    "sample_rows": int(len(df)),
                })
            except Exception as e:
                diag["candidate_tables"].append({
                    "table_name": table_name,
                    "code_col": code_col,
                    "market_col": market_col,
                    "date_col": date_col,
                    "columns": item["columns"],
                    "error": str(e),
                })

        if all_samples:
            out_df = pd.concat(all_samples, ignore_index=True)
            out_df.to_csv(out_csv, index=False, encoding="utf-8-sig")
        else:
            out_df = pd.DataFrame()

        out_json.write_text(json.dumps(diag, ensure_ascii=False, indent=2), encoding="utf-8")

        print(f"诊断文件: {out_json}")
        if len(out_df):
            print(f"样例 CSV: {out_csv}")
        else:
            print("没有导出样例 CSV，因为没有取到样例行。")

    finally:
        con.close()


if __name__ == "__main__":
    main()
