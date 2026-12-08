# Classification d’activité à partir de texte avec le CPV

Projet individuel de NLP réalisé par [Me-K](https://github.com/Me-K). Le TP1 part d’un problème d’accueil sur une plateforme de veille. Lorsqu’une entreprise ne renseigne pas son activité à l’inscription, le texte de son site pourrait aider à lui suggérer des contenus pertinents. Cette version expose une API FastAPI qui reçoit ce texte et prédit la division CPV la plus proche.

## Contexte du TP

L’énoncé et le rapport de cours décrivent un classifieur de texte entraîné sur des annonces de marchés publics. La cible est la division du premier code CPV associé à l’objet de l’annonce. Une division correspond aux **deux premiers chiffres** du code. L’implémentation du notebook initial en utilisait un seul. Ce dépôt applique le niveau de granularité décrit dans le rapport. [Nomenclature CPV officielle](https://ted.europa.eu/en/simap/cpv)

Le modèle utilise une représentation TF-IDF sur les mots et les groupes de deux mots, suivie d’un SVM linéaire. Pour essayer l’hypothèse du TP sur un site, copier le texte visible d’une page de présentation ou d’une page de services, puis l’envoyer à l’API. Le CPV décrit l’objet d’un marché et sert ici d’indice d’activité.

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

Ouvrir la [documentation interactive de l’API locale](http://127.0.0.1:8000/docs) ou exécuter la commande suivante dans un autre terminal. Sous Linux et macOS, utiliser `.venv/bin/python`.

```powershell
$body = @{ text = "Fourniture de licences logicielles de gestion" } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/classify -Method Post -ContentType 'application/json; charset=utf-8' -Body $body
```

L’API renvoie le code de division, son libellé et le mode utilisé. Le mode `demo` entraîne un modèle sur des exemples fictifs couvrant trois divisions. Il sert à tester l’interface et prépare une réponse de type `{"division":"48","label":"Logiciels et systèmes d’information","model":"demo"}` pour l’exemple ci-dessus.

## Entraîner et servir un modèle avec les données du TP

Placer l’archive JSON Lines compressée `data.gz` et le classeur `cpv_2008_fr.xls` du TP dans `data/`. Le script lit les champs `objet`, `orig_lang` et `cpv`. Il conserve les objets en français dont le premier code CPV est valide. Les données, le PDF, le classeur et le modèle généré restent locaux.

```powershell
& $py cpv.py --data data/data.gz --cpv-table data/cpv_2008_fr.xls --output out/model.joblib
$env:CPV_MODEL = (Resolve-Path 'out/model.joblib').Path
& $py -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Lancer ce serveur après avoir arrêté le serveur de démonstration. La variable `CPV_MODEL` désigne le fichier produit par la commande d’entraînement locale. Elle active le mode `trained`.

## Protocole d’évaluation

Par défaut, le script prend les 30 000 premiers titres français distincts admissibles dans l’ordre du fichier. Il regroupe les titres identiques après normalisation de la casse et des espaces, écarte les titres associés à plusieurs divisions dans cet échantillon et conserve les divisions comptant au moins dix titres. Il sépare les titres et leurs étiquettes ensemble, avec une validation stratifiée à 20 % et une graine de 42. Il affiche la précision, le rappel et le F1 par division, puis réentraîne le modèle exporté sur les titres retenus.

## Résultats de la version corrigée

L’échantillon local contient 29 692 titres répartis sur 44 divisions. Sur les 5 939 titres de validation, le modèle atteint **69,56 % d’exactitude** et **53,33 % de F1 macro**. Les écarts entre les divisions sont marqués. Le F1 de la division `45` (construction) atteint 79,70 % sur 1 093 titres de validation. Celui de la division `41` (eau collectée et traitée) est de 0 % sur quatre titres.

Le rapport du TP indique un score historique d’environ 85 %, obtenu avec le protocole de l’époque. Les résultats de cette version portent sur la classification à deux chiffres d’objets d’annonces. Le transfert vers des pages web d’entreprises reste à mesurer.
