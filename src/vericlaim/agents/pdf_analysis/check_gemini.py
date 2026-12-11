"""Connexion explicite : uv run python -m vericlaim.agents.pdf_analysis.check_gemini."""

import argparse
import json

from .gemini_client import GeminiClient, GeminiConfig, GeminiError


def main() -> int:
    parser = argparse.ArgumentParser(description="Un appel texte synthétique à Gemini.")
    parser.add_argument(
        "--confirm-free-tier", action="store_true",
        help="Confirmer que le projet AI Studio est en Free Tier, sans facturation activée.",
    )
    args = parser.parse_args()
    if not args.confirm_free_tier:
        parser.error("Vérifier le Free Tier dans AI Studio puis ajouter --confirm-free-tier.")
    try:
        config = GeminiConfig.from_env()
        with GeminiClient(config) as client:
            result = client.check_connection()
    except GeminiError as exc:
        print(json.dumps({"status": "failed", "error": str(exc)}, ensure_ascii=False))
        return 1
    except Exception:
        print('{"status":"failed","error":"Initialisation ou fermeture du SDK impossible."}')
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
