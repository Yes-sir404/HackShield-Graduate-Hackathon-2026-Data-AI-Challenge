"""Client Gemini réutilisable ; aucune extraction ni décision métier ici."""

import os
from collections.abc import Mapping
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict, SecretStr


# Offre gratuite vérifiée le 2026-12-11 ; réviser explicitement avant ajout.
FREE_TIER_MODELS = frozenset({"gemini-3.5-flash-lite"})


class GeminiError(RuntimeError):
    """Erreur publique sans contenu de document ni détail de requête."""


class GeminiConfig(BaseModel):
    model_config = ConfigDict(frozen=True)
    api_key: SecretStr
    model: str

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "GeminiConfig":
        env = os.environ if environ is None else environ
        key = env.get("GEMINI_API_KEY", "").strip()
        model = env.get("GEMINI_MODEL", "").strip()
        if not key:
            raise GeminiError("GEMINI_API_KEY manquante.")
        if model not in FREE_TIER_MODELS:
            raise GeminiError("GEMINI_MODEL absent ou non validé pour le Free Tier.")
        return cls(api_key=SecretStr(key), model=model)


class GeminiClient:
    """SDK injectable pour tests hors réseau ; un seul modèle, un seul essai."""

    def __init__(self, config: GeminiConfig, *, sdk_client: Any = None) -> None:
        if not config.api_key.get_secret_value().strip():
            raise GeminiError("GEMINI_API_KEY manquante.")
        if config.model not in FREE_TIER_MODELS:
            raise GeminiError("Modèle non validé pour le Free Tier.")
        self.model = config.model
        self._sdk = sdk_client if sdk_client is not None else genai.Client(
            api_key=config.api_key.get_secret_value(),
            vertexai=False,
            http_options=types.HttpOptions(
                timeout=30_000,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )

    def generate(self, contents: Any, *, response_schema: Any = None, max_output_tokens: int = 256) -> Any:
        """Retourne la réponse SDK, dont les compteurs de tokens si disponibles."""
        config = types.GenerateContentConfig(max_output_tokens=max_output_tokens)
        if response_schema is not None:
            config.response_mime_type = "application/json"
            config.response_json_schema = (
                response_schema.model_json_schema()
                if hasattr(response_schema, "model_json_schema") else response_schema
            )
        try:
            return self._sdk.models.generate_content(
                model=self.model, contents=contents, config=config,
            )
        except Exception as exc:
            # Ne jamais propager le message SDK : il peut contenir des secrets.
            code = getattr(exc, "code", None)
            messages = {
                400: "Requête ou clé Gemini invalide.",
                401: "Authentification Gemini refusée.",
                403: "Accès Gemini refusé : vérifier la clé et les autorisations.",
                404: "Modèle Gemini indisponible. Aucun remplacement effectué.",
                429: "Quota Gemini dépassé. Aucun nouvel essai automatique.",
                500: "Service Gemini indisponible.",
                503: "Service Gemini temporairement indisponible.",
            }
            raise GeminiError(messages.get(code, "Échec Gemini : réseau, délai ou service indisponible.")) from None

    def check_connection(self) -> dict[str, str]:
        response = self.generate("Reply with exactly: API OK")
        if getattr(response, "text", None) is None or response.text.strip() != "API OK":
            raise GeminiError("Réponse de connexion inattendue ou vide.")
        return {"status": "ok", "model": self.model}

    def close(self) -> None:
        self._sdk.close()

    def __enter__(self) -> "GeminiClient":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()
