# Classification d’activité à partir de texte avec le CPV

Projet individuel de NLP réalisé par [Me-K](https://github.com/Me-K). Le TP1 part d’un problème d’accueil sur une plateforme de veille. Lorsqu’une entreprise ne renseigne pas son activité à l’inscription, le texte de son site pourrait aider à lui suggérer des contenus pertinents. Cette version expose une API FastAPI qui reçoit ce texte et prédit la division CPV la plus proche.

## Contexte du TP

L’énoncé et le rapport de cours décrivent un classifieur de texte entraîné sur des annonces de marchés publics. La cible est la division du premier code CPV associé à l’objet de l’annonce. Une division correspond aux **deux premiers chiffres** du code. L’implémentation du notebook initial en utilisait un seul. Ce dépôt applique le niveau de granularité décrit dans le rapport. [Nomenclature CPV officielle](https://ted.europa.eu/en/simap/cpv)

Le CPV décrit l’objet d’un marché et sert ici d’indice d’activité. Pour essayer l’hypothèse du TP sur un site, copier le texte visible d’une page de présentation ou de services, puis l’envoyer à l’API.

```mermaid
flowchart LR
    Texte["Texte en français"] --> TFIDF["TF-IDF sur les mots et les bigrammes"]
    TFIDF --> SVM["SVM linéaire"]
    SVM --> CPV["Division CPV à deux chiffres"]
    CPV --> Libelle["Libellé français"]
```

## Démarrer l’API de démonstration

Avec Python 3.13 et PowerShell sous Windows.

```powershell
git clone https://github.com/Me-K/cpv-activity-classification.git
cd cpv-activity-classification
python -m venv .venv
$py = '.venv/Scripts/python.exe'
& $py -m pip install -r requirements.txt
& $py -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Sous Linux et macOS, remplacer la définition de `$py` par l’appel direct à `.venv/bin/python`. Pour tester le serveur, ouvrir la documentation interactive ou exécuter la requête ci-dessous dans un autre terminal. [Documentation interactive de l’API locale](http://127.0.0.1:8000/docs)

```powershell
$body = @{ text = "Fourniture de licences logicielles de gestion" } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/classify -Method Post -ContentType 'application/json; charset=utf-8' -Body $body
```

Le mode `demo` entraîne au démarrage un modèle sur des exemples fictifs de construction, de logiciels et de gestion des déchets. Pour l’exemple ci-dessus, la réponse est la suivante.

```json
{
  "division": "48",
  "label": "Logiciels et systèmes d’information",
  "model": "demo"
}
```

### Contrat de l’API

| Champ ou statut | Signification |
|---|---|
| `POST /classify` | Reçoit un JSON contenant `text`, de 1 à 20 000 caractères après suppression des espaces aux extrémités |
| `division` | Chaîne à deux chiffres, qui peut commencer par zéro |
| `label` | Libellé français de la division, ou `null` si la table ne contient pas cette division |
| `model` | `demo` pour le modèle fictif, `trained` pour le modèle chargé depuis `CPV_MODEL` |
| `422` | Champ absent ou invalide, texte vide, ou aucun terme reconnu par le vocabulaire du modèle |

## Entraîner et servir un modèle avec les données du TP

Placer l’archive JSON Lines compressée `data.gz` et le classeur `cpv_2008_fr.xls` du TP dans `data/`. Le script conserve les objets en français dont le code CPV principal est valide. Les données de cours, le classeur, le PDF et les fichiers générés restent locaux.

| Entrée | Format attendu |
|---|---|
| `data/data.gz` | Un objet JSON par ligne, avec `objet` (texte), `orig_lang` (code de langue) et `cpv` (liste de codes CPV). Le premier code définit la division. |
| `data/cpv_2008_fr.xls` | Première feuille avec les colonnes `CODE` et `FR`. Les lignes de forme `XX000000-Y` donnent les libellés des divisions. |
| `out/model.joblib` | Fichier produit par l’entraînement. Il contient le pipeline TF-IDF et SVM ainsi que les libellés. |

Exemple fictif d’une ligne JSON avant compression.

```json
{"objet":"Travaux de rénovation d’une école", "orig_lang":"FR", "cpv":["45453000"]}
```

```powershell
& $py cpv.py --data data/data.gz --cpv-table data/cpv_2008_fr.xls --output out/model.joblib
$env:CPV_MODEL = (Resolve-Path 'out/model.joblib').Path
& $py -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Lancer ce serveur après avoir arrêté le serveur de démonstration. La variable `CPV_MODEL` pointe vers le fichier produit par l’entraînement local et active le mode `trained`. Pour revenir à la démonstration sous PowerShell, supprimer la variable de la session avec `Remove-Item Env:CPV_MODEL` et relancer Uvicorn.

## Protocole d’évaluation

1. Lire les titres français dans l’ordre de l’archive jusqu’à atteindre 30 000 titres distincts admissibles. L’option `--limit` règle cette limite.
2. Normaliser la casse et les espaces pour dédupliquer les titres. Écarter ceux qui ont plusieurs divisions dans l’échantillon lu, puis conserver les divisions comptant au moins dix titres par défaut (`--min-per-class`).
3. Séparer ensemble les titres et leurs étiquettes, avec une validation stratifiée à 20 % et une graine de 42. Ajuster le vocabulaire TF-IDF et le SVM sur la partition d’entraînement.
4. Calculer les scores sur la validation, puis réentraîner un modèle sur tous les titres retenus avant de l’exporter.

## Résultats de la version corrigée

L’échantillon local contient 29 692 titres répartis sur 44 divisions. Sur les 5 939 titres de validation, le modèle atteint **69,56 % d’exactitude** et **53,33 % de F1 macro**. Les écarts entre les divisions sont marqués. Le F1 de la division `45` (construction) atteint 79,70 % sur 1 093 titres de validation. Celui de la division `41` (eau collectée et traitée) est de 0 % sur quatre titres.

Le F1 macro donne le même poids à chaque division. L’exactitude donne le même poids à chaque titre. Le rapport du TP indique un score historique d’environ 85 % sur l’ancien protocole. Les chiffres ci-dessus décrivent un échantillon pris dans l’ordre du fichier et une validation sur des titres d’annonces. La généralisation à des sites d’entreprises ou à des annonces sur une période ultérieure reste à évaluer.
