# Kafka local pour FraudGuard

Depuis la racine du projet, avec Docker Desktop en mode Linux et Python 3.12,
activer le même environnement dans chaque terminal PowerShell avec
`.\.venv\Scripts\Activate.ps1`. Installer les dépendances une fois avec
`python -m pip install -r requirements.txt`. Les artefacts et le CSV brut
doivent être présents aux chemins indiqués dans `configs/config.yaml`.

## Démonstration

1. Démarrer le broker KRaft et créer les deux topics à une partition.

   ```powershell
   docker compose up -d
   docker compose ps -a
   docker compose exec kafka /opt/kafka/bin/kafka-topics.sh --bootstrap-server 127.0.0.1:9092 --describe --topic transactions
   ```

   Attendre que le service kafka soit healthy et que topic termine avec le code 0.

2. Lancer l'API et attendre la fin du chargement du modèle.

   ```powershell
   python -m uvicorn src.api.main:app --reload
   ```

3. Dans un autre terminal, lancer le consommateur.

   ```powershell
   python -m src.streaming.consumer
   ```

4. Dans un troisième terminal, publier cinq lignes espacées de 0,5 seconde.

   ```powershell
   python -m src.streaming.producer --limit 5 --interval 0.5
   docker compose exec kafka /opt/kafka/bin/kafka-consumer-groups.sh --bootstrap-server 127.0.0.1:9092 --describe --group fraud-detection-group
   ```

   Comparer les UUID des lignes Published et Scored, vérifier les POST 200
   dans Uvicorn puis un LAG de 0 une fois le traitement terminé.
   Chaque exécution reprend au début du CSV avec de nouveaux UUID.
   Seuls Time, Amount, V1 à V28 et transaction_id transitent. Le score,
   la classe et le statut viennent de FastAPI. FRAUD produit un avertissement.

## Réglages et reprise

La section kafka du YAML fixe le broker, le topic, le groupe, l'URL de l'API,
le délai HTTP en secondes et le nombre total de tentatives. Les options CLI
remplacent interval_seconds et max_transactions (null pour lire tout le CSV).
Garder le topic et l'adresse du broker synchronisés avec docker-compose.yml.
La configuration locale ne nécessite aucune variable d'environnement.

## Quarantaine et reprise

Le consommateur traite un enregistrement à la fois. Une prédiction valide
doit porter le même identifiant que la requête. Un JSON illisible, un ID
absent, une violation du schéma ou un HTTP 422 déclenche la mise en
quarantaine dans `transactions_dlq` (paramètre `topic_dlq`).

La clé et la valeur Kafka restent identiques octet par octet, même pour un
message binaire ou nul. Les en-têtes suivants sont encodés en UTF-8.

| En-tête | Contenu |
|---|---|
| source_topic | Topic source |
| source_partition | Numéro de partition |
| source_offset | Offset du message rejeté |
| quarantined_at | Horodatage ISO 8601 en UTC |
| reason | Motif du rejet |

Inspecter les messages depuis la racine du dépôt. La console peut afficher
des caractères de remplacement pour les valeurs binaires. Utiliser Ctrl+C pour sortir.

```powershell
docker compose exec kafka /opt/kafka/bin/kafka-console-consumer.sh --bootstrap-server 127.0.0.1:9092 --topic transactions_dlq --from-beginning --property print.headers=true --property print.key=true --property print.offset=true
```

Les erreurs de transport et les codes 408, 429, 500, 502, 503 et 504 sont
réessayés dans la limite de http_attempts. Une réponse de prédiction
incohérente ou un échec technique persistant arrête le traitement sans
quarantaine de la transaction valide. Rétablir le service puis relancer
le consommateur. À la connexion Kafka, trois essais sont prévus pour les
erreurs récupérables. La publication DLQ utilise acks=all, deux réessais
et une attente de confirmation de 30 secondes maximum après envoi.

Le commit manuel de l'offset suivant sur la seule partition concernée
attend une prédiction validée ou l'accusé de réception DLQ. Si la publication
échoue, aucun commit n'est demandé. Le consommateur attend la réponse du
commit avant de poursuivre (trois essais sur erreur récupérable, arrêt si
la confirmation reste inconnue après 10 secondes). Cette attente utilise
des méthodes internes de kafka-python-ng 2.2.3 à revérifier lors des mises à jour.

La livraison est *at-least-once*. Un arrêt entre publication et commit,
ou un accusé perdu, peut produire une seconde copie en DLQ ou une nouvelle
prédiction. Pour repérer les doublons, comparer le triplet topic, partition
et offset d'origine. Aucun mécanisme de déduplication automatique n'est installé.

## Démonstration de la DLQ

Avec Kafka et FastAPI démarrés, arrêter les autres producteurs et consommateurs
locaux puis exécuter depuis la racine du dépôt.

```powershell
python -m src.streaming.demo_dlq
```

Le script écrit quatre messages sur transactions et lit à partir de l'offset
initial de fin avec un groupe dédié. Il attend une prédiction, deux rejets
(JSON tronqué puis montant négatif) et une dernière prédiction. Vérifier les
quatre lignes Committed successives. Le script contrôle le commit final et
relit les deux clés, valeurs et provenances en DLQ. Les messages restent sur
le topic principal. Le groupe habituel les traitera aussi à sa reprise,
ce qui peut créer deux nouvelles copies en quarantaine.

Arrêter les processus Python avec Ctrl+C puis utiliser `docker compose stop`.
Le broker est réservé au développement local, sans persistance garantie après
suppression des conteneurs.

## Tests sans broker

```powershell
python -m pytest tests/test_kafka_producer.py tests/test_kafka_consumer.py -v
python -m pytest tests/ -v
```
