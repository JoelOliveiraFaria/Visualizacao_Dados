"""Reproduz a Parte I dos dados brutos às figuras, num só comando.

    python run_all.py                  dados -> figuras de referência -> diagrama -> testes
    python run_all.py --year 2002      o mesmo, com outro ano (o Gapminder só tem anos de 5 em 5)
    python run_all.py --llm            + corre os 13 cenários com o Gemini (precisa de GOOGLE_API_KEY no .env)
    python run_all.py --notebook       + executa notebooks/Parte1.ipynb e guarda as saídas (precisa de nbclient)
    python run_all.py --skip-tests     salta o pytest

Passos (cada um falha cedo com uma mensagem clara):
  1. data_prep   data/gapminder.tsv -> data/gapminder_clean.csv + data/variable_profile.json
  2. plots       15 figuras de referência (F1-F6, G1-G9) em outputs/figures/
  3. diagrama    outputs/graph.mmd (grafo do pipeline, em Mermaid)
  4. testes      pytest (LLM simulado: sem rede, sem custos)
  5. --llm       13 cenários com o LLM real -> outputs/scenarios_results.json + outputs/logs/
  6. --notebook  executa notebooks/Parte1.ipynb
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def step(n: int, title: str, fn) -> None:
    print(f"\n[{n}] {title}", flush=True)
    t0 = time.time()
    try:
        fn()
    except SystemExit:
        raise
    except Exception as e:  # mensagem curta; o traceback completo só com --debug
        if "--debug" in sys.argv:
            raise
        raise SystemExit(f"\nFalhou no passo {n} ({title}): {type(e).__name__}: {e}")
    print(f"    ok ({time.time() - t0:.1f}s)", flush=True)


def run_data():
    from src import data_prep
    data_prep.main()


def run_plots(year: int):
    from src import plots, plots_trends
    plots.main(year)
    plots_trends.main(year)


def run_diagram():
    from src.agents.pipeline import save_pipeline_diagram
    print("   ", save_pipeline_diagram())


def run_tests():
    res = subprocess.run([sys.executable, "-m", "pytest", "-q", "--no-header"], cwd=ROOT)
    if res.returncode != 0:
        raise SystemExit("\nOs testes falharam (ver acima).")


def run_scenarios():
    from src import scenarios
    scenarios.main([])


def run_notebook():
    try:
        import nbformat
        from nbclient import NotebookClient
    except ImportError:
        raise SystemExit("Faltam nbformat/nbclient/ipykernel: pip install nbformat nbclient ipykernel")
    path = ROOT / "notebooks" / "Parte1.ipynb"
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, timeout=900, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}).execute()
    nbformat.write(nb, path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--year", type=int, default=2007, help="ano das figuras de referência (default 2007)")
    ap.add_argument("--llm", action="store_true", help="corre os cenários com o Gemini (gasta quota da API)")
    ap.add_argument("--notebook", action="store_true", help="executa o notebook e guarda as saídas")
    ap.add_argument("--skip-tests", action="store_true", help="não corre o pytest")
    ap.add_argument("--debug", action="store_true", help="mostra o traceback completo se um passo falhar")
    args = ap.parse_args()

    if args.llm and args.year != 2007:
        print(f"Nota: --year {args.year} só afeta as figuras de referência; os cenários (--llm) têm o ano "
              "no próprio pedido (2007). Os resultados anteriores em outputs/scenarios_results.json serão substituídos.")
    t0 = time.time()
    n = 1
    step(n, "Dados: bruto -> limpo + dicionário de variáveis", run_data); n += 1
    step(n, f"Figuras de referência F1-F6, G1-G9 e H1-H8 (ano {args.year})", lambda: run_plots(args.year)); n += 1
    step(n, "Diagrama do pipeline (outputs/graph.mmd)", run_diagram); n += 1
    if not args.skip_tests:
        step(n, "Testes (pytest, LLM simulado)", run_tests); n += 1
    if args.llm:
        step(n, "Cenários com o LLM real (13 pedidos)", run_scenarios); n += 1
    if args.notebook:
        step(n, "Notebook notebooks/Parte1.ipynb", run_notebook); n += 1
    print(f"\nConcluído em {time.time() - t0:.0f}s. Figuras em outputs/figures/.")


if __name__ == "__main__":
    main()
