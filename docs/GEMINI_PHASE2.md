# Gemini — phase 2 : configuration et connexion

Le SDK officiel `google-genai` est installé par `uv` dans `.venv`.
Le client se trouve dans `src/vericlaim/agents/pdf_analysis/gemini_client.py`.
Il est indépendant des agents de décision ; aucune extraction n'est encore branchée.

## Modèle et coût

Vérification officielle du 11 décembre 2026 : `gemini-3.5-flash-lite`
accepte texte, images et PDF ainsi que les sorties structurées ; ses entrées
et sorties standard sont disponibles gratuitement sous les limites du Free Tier.

- https://aistudio.google.com/docs/models/gemini-3.5-flash-lite
- https://aistudio.google.com/docs/pricing#gemini-3.5-flash-lite
- https://ai.google.dev/gemini-api/docs/quickstart

Cette phase autorise uniquement cet identifiant vérifié via GEMINI_MODEL.
Un autre identifiant est rejeté localement ; aucun fallback automatique.
Le client ne configure ni facturation, ni outils payants, ni Vertex AI.
Un modèle éligible au Free Tier peut néanmoins être facturé sur un projet payant :
vérifier dans AI Studio que le projet est en Free Tier et ne pas activer la facturation.
Le SDK ne permet pas de certifier cet état. Le drapeau CLI est une confirmation
utilisateur, pas un contrôle de facturation distant.
Les quotas et disponibilités peuvent évoluer ; HTTP 429 arrête l'appel.

## Configuration Bash

Créer une nouvelle clé dans https://aistudio.google.com/api-keys si une ancienne
clé a été exposée. Ne jamais mettre la clé dans une conversation ou Git.

```bash
uv sync --locked
source .venv/bin/activate
read -r -s -p "Nouvelle clé Gemini : " GEMINI_API_KEY
export GEMINI_API_KEY
export GEMINI_MODEL=gemini-3.5-flash-lite
```

La saisie `read -s` est invisible et la valeur n'est pas dans l'historique Bash.
Alternative : créer manuellement un `.env` local à partir du modèle
`docs/gemini.env.example`, puis charger ce fichier explicitement via uv :

```bash
uv run --env-file .env python -m vericlaim.agents.pdf_analysis.check_gemini --confirm-free-tier
```

Le fichier `.env` est déjà ignoré par Git. Le fichier officiel `.env.example`
reste intact. Le client lit l'environnement ; il ne charge pas implicitement un fichier.

## Connexion réelle minimale

Après vérification du Free Tier dans AI Studio :

```bash
uv run python -m vericlaim.agents.pdf_analysis.check_gemini --confirm-free-tier
```

Un seul appel demande `Reply with exactly: API OK`. Aucun document n'est transmis.
Succès attendu (exemple, pas un résultat mesuré) :

```json
{"status": "ok", "model": "gemini-3.5-flash-lite"}
```

Le code de sortie vaut 1 en cas d'échec, 2 si la confirmation manque.
Les messages publics sont génériques et n'affichent pas la réponse SDK brute.
Le délai est de 30 secondes, sans retry automatique dans cette phase.
La méthode `generate` retourne la réponse SDK et ses métadonnées d'usage,
et accepte un schéma optionnel pour les prochaines phases.

## Vérification hors réseau

```bash
uv run pytest tests/test_gemini_client.py -q
uv run pytest tests/test_gemini_client.py tests/test_image_analysis_agent.py tests/test_pdf_analysis_agent.py tests/test_evidence_adapter.py tests/test_orchestrator_e2e.py -q
```

Les tests utilisent exclusivement des mocks et des clés fictives.
Résultat phase 2 : 57 tests réussis dans le périmètre ci-dessus.
L'échec préexistant de validation des chemins Windows en ingestion est hors périmètre.
La connexion réelle reste à vérifier avec une nouvelle clé locale et un projet Free Tier.
La phase 3 n'est pas commencée.
