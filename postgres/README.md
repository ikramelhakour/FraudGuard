# PostgreSQL local

Depuis la racine du dépôt, utiliser un compte Windows personnel et limiter les
droits de lecture de ce dossier. Les fichiers locaux de secrets sont en clair.

```powershell
# Une seule fois, avant la première initialisation du volume
.\.venv\Scripts\python.exe -m src.database.init_local
docker compose --profile db config --quiet
docker compose --profile db up -d --wait postgres
docker compose --profile db ps postgres
docker compose exec -T postgres psql -U postgres -d fraudguard_db -c "\dp fraud.predictions"
```

Le générateur refuse d'écraser .env et .env.admin. Le premier fournit le
mot de passe applicatif à Compose et au consommateur. Le second contient
uniquement le secret d'administration pour l'initialisation. Ne pas afficher
ces fichiers ni publier de sortie de diagnostic contenant l'environnement.
Les variables du processus priment sur .env. Le script SQL ne s'exécute
que sur un volume vierge. Modifier un fichier de secret ne change pas un
mot de passe sur un volume existant. Pour une rotation, utiliser la commande
interactive `\password fraudguard_app` dans psql en tant que postgres via
le socket local puis synchroniser le secret et redémarrer le consommateur.

Le producteur, FastAPI et Kafka ne nécessitent aucun accès SQL. Lancer l'API
et Kafka comme auparavant. Le consommateur lit FG_DB_ENABLED au démarrage.
Sans ce paramètre ou avec 0, il fonctionne sans base. Avec 1, une panne
SQL interrompt la consommation avant confirmation de l'offset. Corriger
la panne puis relancer le consommateur. Chaque transaction_id est unique.
La première prédiction conservée prévaut pour toutes les relectures.
Les messages en DLQ ne produisent aucune ligne.

Pour un serveur distant, fournir FG_DB_HOST (nom DNS), FG_DB_PORT et
FG_DB_CA (chemin local du certificat de l'autorité). Configurer séparément
le serveur avec TLS, des règles hostssl restrictives et un pare-feu.
Le service Compose est réservé au développement local.

## Tests d'intégration

Dans une nouvelle session PowerShell, réserver les ports 15439 et 19092.
Utiliser exclusivement un projet Compose dédié. Les tests créent des
topics et insèrent des prédictions synthétiques. L'API HTTP est simulée.

```powershell
$env:FG_ADMIN_FILE = './.env.auditadmin'
$env:FG_DB_PASSWORD = Get-Content .env.auditapp -Raw
$env:FG_DB_HOST = '127.0.0.1'
$env:FG_DB_PORT = '15439'
$env:FG_DB_ENABLED = '1'
$env:FG_ISOLATED_TEST = '1'
$argsCompose = @('-p','fgsecurity714','-f','docker-compose.yml','-f','tests/compose.integration.yml','--profile','db')
docker compose @argsCompose up -d --wait postgres kafka
if ($LASTEXITCODE -eq 0) {
    .\.venv\Scripts\python.exe -m pytest -q -p no:cacheprovider tests
}
docker compose @argsCompose stop postgres kafka
```

Sur une nouvelle machine, générer au préalable les deux fichiers de test
avec la commande suivante, uniquement si les deux sont absents et le volume
de test est vierge.

```powershell
.\.venv\Scripts\python.exe -c "from pathlib import Path; import secrets; [Path('.env.audit'+n).open('x').write(secrets.token_hex(32)) for n in ('admin','app')]"
```

Fermer ensuite cette session pour ne pas conserver les variables de test.
