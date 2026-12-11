# Pipeline multimodal & intelligence documentaire (Salim + Adaptateur partagé)

Ce document décrit les deux composants multimodaux développés par **Salim** (`ImageAnalysisAgent` et `PDFAnalysisAgent`) et leur raccordement au système VeriClaim via `EvidenceAdapter`.

## 1. `ImageAnalysisAgent` (`src/vericlaim/agents/image_analysis/`)

### Séparation stricte : fixtures SVG vs inférence CV réelle
- **Actuellement en production hors ligne (`SVGFixtureImageBackend`)** : réutilise `analyze_svg_image` (`vericlaim.vision.svg_analyzer`) exclusivement sur les fixtures `.svg` fournies par le hackathon. Le champ `is_synthetic_fixture` vaut explicitement **`True`** et `model_name = "vericlaim-svg-fixture-analyzer"`.
- **Images raster (`.jpg`, `.jpeg`, `.png`)** : sans backend CV réel branché, `ImageAnalysisAgent` retourne honnêtement `status="unsupported"`, `detected_damage=None`, `confidence=0.0`, `bounding_boxes=[]` — aucune détection n'est jamais fabriquée.

### Stratégie de sélection de modèle CV et évaluation VehiDE (prochaine étape de Salim)
1. **Abstraction interchangeable** : implémenter `ImageAnalysisBackend` (`supports_extension`, `analyze -> ImageAnalysisOutput`) avec `is_synthetic_fixture=False`.
2. **Candidats CV à évaluer hors ligne / localement** : détecteurs pré-entraînés légers orientés dégâts automobiles (ex. YOLO fine-tuné sur dommages carrosserie ou classifieur/détecteur VLM local compatible Python 3.14, à vérifier avant ajout dans `pyproject.toml`), en mesurant précision/rappel par zone sur un échantillon local de VehiDE (non commité dans Git).
3. **Gestion de l'incertitude** : toute prédiction dont `confidence < low_confidence_threshold` (défaut `0.5`) est automatiquement rétrogradée en `status="uncertain"` avec avertissement explicite.

### Backend raster pré-entraîné optionnel

PretrainedDamageBackend accepte des poids locaux d'un modèle
Ultralytics-compatible et ne télécharge jamais de poids pendant l'exécution ou
les tests. Il transmet les types de dommages, scores et bounding boxes réellement
renvoyés par le modèle.

- Les poids restent hors Git et leur licence doit être validée avant utilisation.
- Sans poids ou runtime local, l'agent retourne le statut failed de manière
  traçable ; aucune détection n'est fabriquée.
- Un modèle de dommages seul ne détermine pas une pièce automobile. La valeur
  vehicle_zone égale à zone non identifiee est donc conservée tant qu'un modèle
  de pièces distinct n'a pas été évalué.
- Les SVG du dépôt restent des fixtures et ne constituent pas une prédiction
  CV réelle.

## 2. `PDFAnalysisAgent` (`src/vericlaim/agents/pdf_analysis/`)

### Stratégie d'extraction documentaire (stdlib Python, zéro dépendance lourde)
- **Devis texte synthétiques (`.txt`)** : extraction des champs (`reference`, `vehicle_model`, `damaged_zone`, `amount_eur`, `estimate_date`, `policy_id`, `repair_description`) avec provenance de section (`fichier#Section`).
- **PDF natifs (`.pdf`)** : vérification stricte de l'en-tête `%PDF-` et des marqueurs de structure (`%%EOF` / `endobj`), décompression sécurisée des flux texte et détection des tableaux simples délimités par `|`.
- **PDF scannés et stratégie OCR (`OCRBackend`)** :
  - Si le texte natif extrait contient moins de `min_text_chars_for_native_pdf` (défaut `20`) caractères alphanumériques, le document est marqué `is_scanned=True`.
  - Si un `OCRBackend` est configuré (`enable_ocr_fallback=True`), `PDFAnalysisAgent` extrait le texte via OCR (`status="ocr_extracted"`, `ocr_applied=True`).
  - Sinon, il retourne `status="scanned_ocr_required"` sans jamais fabriquer de champ manquant.
- **Distinction échec vs incomplétude** : un document lisible auquel il manque certains champs retourne `status="partial"` + `missing_fields`, tandis qu'un fichier corrompu/binaire/inexistant retourne `status="failed"`.

## 3. Provenance et adaptation (`EvidenceAdapter`)

Chaque fait extrait conserve :
- son `source_ref` d'origine (et `page_number` pour les PDF),
- le modèle/parseur source (`model_name`, `model_version` ou `parser_name`, `parser_version`),
- un statut fidèle empêchant le futur arbitre d'accuser le client de fraude en cas de pièce manquante ou illisible.

## 4. Commandes de tests

- Tests Image isolés : `uv run pytest tests/test_image_analysis_agent.py -q`
- Tests PDF/OCR isolés : `uv run pytest tests/test_pdf_analysis_agent.py -q`
- Tests Adaptateur partagé : `uv run pytest tests/test_evidence_adapter.py -q`
- Tests orchestrateur multimodal E2E : `uv run pytest tests/test_orchestrator_e2e.py -q`

## 5. Raccordement à la décision

`AgentOrchestrator.run_decision(...)` exécute d'abord l'analyse et sa validation,
puis appelle `evaluate_decision()` avec uniquement l'EvidenceStore validé et les
clauses parsées/récupérées. Une analyse non validée bloque explicitement la
décision. Les références aux preuves et aux clauses restent distinctes dans la
sortie structurée ; `evaluator_record()` fournit aussi le champ combiné
`citations` attendu pour la démonstration.

Pour le contrat synthétique, `run_decision_from_claim(...)` construit l'EvidenceStore
déterministe et lit le chemin de contrat fourni. `run_multimodal_decision_from_claim(...)`
passe par les agents image/document et `EvidenceAdapter` avant le même moteur de
décision. Un futur backend Gemini devra respecter `PDFAnalysisBackend` et retourner
`PDFAnalysisOutput`; les faits extraits et leur provenance seront adaptés avant
d'arbitrage. Un `GeminiPDFAnalysisBackend` et un `GeminiImageRouter` peuvent être
injectés explicitement dans l'orchestrateur; sans injection, le pipeline reste sur
les backends locaux et ne fait aucun appel réseau. Les appels Gemini réels sont
bornés et décrits dans `GEMINI_PHASE3.md`.
