# Rapport d avancement multimodal Salim

## Objet du rapport

Ce rapport présente l état de la partie multimodale de VeriClaim. Elle couvre
l analyse des images de dommages et l extraction documentaire PDF. Son objectif
est de fournir à Yassir des preuves structurées, traçables et validées. Les
agents multimodaux ne prennent jamais de décision de couverture ou de fraude.

## Résumé

Le socle Image et PDF est prêt pour l intégration avec le Core AI. Les sorties
sont structurées avec Pydantic, conservent leur provenance et sont converties
en EvidenceStore par EvidenceAdapter. Un backend de modèle pré entraîné est
implémenté mais reste optionnel : aucun poids réel et aucune image VehiDE ne
sont actuellement intégrés au dépôt.

| Élément | État | Remarque |
| --- | --- | --- |
| Analyse SVG synthétique | Prêt | Démonstration déterministe |
| Analyse JPG PNG avec modèle local | Prêt à activer | Poids et runtime externes requis |
| Extraction document texte | Prêt | Référence, zone, montant et date |
| Extraction PDF natif multi pages | Prêt | Provenance par page |
| OCR PDF scanné | Interface prête | Revue humaine sans OCR configuré |
| Intégration EvidenceStore | Prête | Via EvidenceAdapter |
| Évaluation VehiDE réelle | À faire | Dataset et poids non téléchargés |

## Architecture de la partie multimodale

```mermaid
flowchart LR
    A[Pièce jointe brute] --> B{Type}
    B -->|SVG| C[SVGFixtureImageBackend]
    B -->|JPG PNG WEBP| D[PretrainedDamageBackend optionnel]
    B -->|TXT PDF| E[PDFAnalysisAgent]
    C --> F[ImageAnalysisOutput]
    D --> F
    E --> G[PDFAnalysisOutput]
    F --> H[EvidenceAdapter]
    G --> H
    H --> I[EvidenceStore validé]
    I --> J[Core AI de Yassir]
```

Règle principale : Yassir reçoit uniquement EvidenceStore. Il ne reçoit jamais
la photo brute, le fichier SVG brut ou le document PDF brut.

## Images de démonstration réellement utilisées

Les visuels ci dessous sont les fixtures synthétiques fournies par le projet.
Ils permettent de démontrer le pipeline mais ne constituent pas des résultats
issus d un modèle Computer Vision réel.

| Vue latérale gauche | Vue pare chocs avant | Vue arrière |
| --- | --- | --- |
| ![Dommage latéral](../data/sample-claim/damage-left-side.svg) | ![Pare chocs](../data/sample-claim/damage-front-bumper.svg) | ![Vue arrière](../data/sample-claim/damage-rear-view.svg) |

## Sorties envoyées au Core AI

### Sortie image

```json
{
  "source_type": "image",
  "detected_damage": true,
  "damage_type": "dent",
  "vehicle_zone": "zone non identifiee",
  "confidence": 0.91,
  "bounding_boxes": [
    {"x_min": 11, "y_min": 22, "x_max": 111, "y_max": 122,
     "label": "dent", "confidence": 0.91}
  ],
  "status": "analyzed",
  "is_synthetic_fixture": false,
  "model_name": "local-pretrained-damage-model"
}
```

Une zone de véhicule n est fournie que si un modèle la détecte réellement. Un
modèle de dommages seul ne permet pas d affirmer front bumper ou left door.

### Sortie PDF

```json
{
  "source_type": "pdf",
  "document_type": "repair_estimate",
  "extracted_fields": [
    {
      "field_name": "amount_eur",
      "value": 1850.0,
      "page_number": 2,
      "source_ref": "devis.pdf#Montant total TTC",
      "confidence": 0.95
    }
  ],
  "status": "extracted"
}
```

## Gestion des limites et des erreurs

```mermaid
flowchart TD
    A[Analyse image ou document] --> B{Résultat exploitable}
    B -->|Oui| C[Preuve structurée]
    B -->|Confiance faible| D[Status uncertain]
    B -->|PDF scanné sans OCR| E[Status scanned_ocr_required]
    B -->|Fichier ou modèle indisponible| F[Status failed]
    C --> G[EvidenceStore]
    D --> H[Revue humaine]
    E --> H
    F --> H
```

- Une confidence faible ne prouve pas l absence de dommage.
- Un document partiel ne crée pas les champs manquants.
- Une erreur de modèle CV ou OCR est conservée dans une sortie structurée.
- Aucun statut image ou PDF ne doit être interprété comme une accusation de fraude.

## Validation technique

Les chiffres ci dessous sont des résultats de tests logiciels. Ils ne sont pas
des métriques de précision d un modèle IA.

```text
Tests Image et PDF
15 passed

Tests correctif de sécurité de chemins
5 passed

Suite complète sur la branche du correctif
296 passed
```

La suite complète sur la branche multimodale doit être relancée après fusion du
correctif de sécurité et rebase sur BRANCH_CORLEONE-DUO.

## Commits et branches

| Branche | Commit | Contenu |
| --- | --- | --- |
| feature/multimodal-cv-pdf-salim | ca1ed42 | Erreurs CV et OCR traçables |
| feature/multimodal-cv-pdf-salim | 9092b3d | Provenance PDF par page |
| feature/multimodal-cv-pdf-salim | e7f4cc0 | Backend de modèle pré entraîné optionnel |
| fix/attachment-path-validation | 7840242 | Rejet des chemins absolus Windows et Unix |

## Actions attendues de Yassir

1. Fusionner le correctif de sécurité dans BRANCH_CORLEONE-DUO.
2. Rebase la branche multimodale sur cette base.
3. Garantir que image_status égal à uncertain devient une preuve uncertain
   dans le Core, sans contradiction automatique.
4. Router les PDF partial et scanned_ocr_required vers une revue humaine.
5. Tester l intégration avec EvidenceAdapter sans transmettre de fichiers bruts.

## Prochaine étape multimodale

Le backend de modèle réel est prêt mais non activé. Avant activation, l équipe
doit valider la licence du modèle choisi, ajouter le runtime nécessaire via uv
et conserver les poids ainsi que VehiDE hors Git. Les métriques réelles à
présenter seront alors précision, rappel, F1, IoU ou mAP et latence.
