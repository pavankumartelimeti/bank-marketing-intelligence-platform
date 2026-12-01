"""Run the whole project pipeline end to end.

    python run_pipeline.py                # download/verify -> clean -> SQL (if MySQL up) -> train -> evaluate
    python run_pipeline.py --skip-sql     # skip MySQL load/analysis
    python run_pipeline.py --skip-train   # reuse existing trained models
"""
import argparse
import time


def step(title, fn):
    print(f"\n{'=' * 8} {title} {'=' * 8}")
    t0 = time.time()
    out = fn()
    print(f"-- done in {time.time() - t0:.1f}s")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-sql", action="store_true")
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()

    from src import data_cleaning, download_data
    step("1/5 Dataset check", download_data.download)
    step("2/5 Data cleaning", data_cleaning.run)

    if args.skip_sql:
        print("\n(skipping SQL step)")
    else:
        from src import sql_analysis
        try:
            step("3/5 MySQL load + business analysis", sql_analysis.run)
        except Exception as exc:  # noqa: BLE001
            print(f"\n[!] SQL step failed ({type(exc).__name__}: {str(exc)[:150]}).\n"
                  "    Check MySQL is running and DB_USER / DB_PASSWORD are set, or use --skip-sql.")

    if not args.skip_train:
        from src import train_model
        step("4/5 Train + tune 3 models", train_model.run)
    from src import evaluate_model
    step("5/5 Evaluate on test set", evaluate_model.run)
    print("\nPipeline finished. Next: uvicorn api.main:app --port 8000  and  streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
