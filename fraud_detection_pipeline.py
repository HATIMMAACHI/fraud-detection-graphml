#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pipeline de Détection de Fraude avec Neo4j
==========================================
Script robuste pour ingérer un dataset PaySim massif (6M lignes) dans Neo4j
avec optimisation des performances et gestion complète des erreurs.
"""

import os
import sys
import pandas as pd
import kagglehub
from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError
from pathlib import Path
import logging
import networkx as nx
import json
from collections import defaultdict

# Configuration du logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class FraudDetectionPipeline:
    """
    Pipeline complet pour l'ingestion et l'analyse de données de transactions
    dans une base de données Neo4j.
    """

    def __init__(self, neo4j_uri: str, neo4j_user: str, neo4j_password: str):
        """
        Initialise le pipeline avec les paramètres de connexion Neo4j.
        
        Args:
            neo4j_uri: URI du serveur Neo4j (ex: 'bolt://localhost:7687')
            neo4j_user: Nom d'utilisateur Neo4j
            neo4j_password: Mot de passe Neo4j
        """
        self.neo4j_uri = neo4j_uri
        self.neo4j_user = neo4j_user
        self.neo4j_password = neo4j_password
        self.driver = None
        self.dataset_path = None

    def connect(self):
        """Établit la connexion au serveur Neo4j."""
        try:
            self.driver = GraphDatabase.driver(
                self.neo4j_uri,
                auth=(self.neo4j_user, self.neo4j_password),
                max_connection_lifetime=3600
            )
            # Vérifier la connexion
            with self.driver.session() as session:
                session.run("RETURN 1")
            logger.info(f"✓ Connecté à Neo4j : {self.neo4j_uri}")
        except Neo4jError as e:
            logger.error(f"✗ Erreur de connexion Neo4j : {e}")
            raise

    def download_dataset(self) -> Path:
        """
        Télécharge le dataset PaySim via kagglehub.
        
        Returns:
            Path: Chemin du dossier téléchargé
        """
        try:
            logger.info("Téléchargement du dataset 'ealaxi/paysim1'...")
            path = kagglehub.dataset_download("ealaxi/paysim1")
            logger.info(f"✓ Dataset téléchargé : {path}")
            return Path(path)
        except Exception as e:
            logger.error(f"✗ Erreur lors du téléchargement : {e}")
            raise

    def find_csv_file(self, dataset_path: Path) -> Path:
        """
        Trouve automatiquement le fichier CSV dans le dossier téléchargé.
        
        Args:
            dataset_path: Chemin du dossier contenant le dataset
            
        Returns:
            Path: Chemin du fichier CSV
        """
        csv_files = list(dataset_path.rglob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"Aucun fichier CSV trouvé dans {dataset_path}")
        
        # Utiliser le plus grand fichier (probablement le dataset principal)
        csv_file = max(csv_files, key=lambda p: p.stat().st_size)
        logger.info(f"✓ Fichier CSV trouvé : {csv_file}")
        logger.info(f"  Taille : {csv_file.stat().st_size / (1024**3):.2f} GB")
        return csv_file

    def create_indexes(self):
        """Crée les index pour optimiser les performances."""
        try:
            with self.driver.session() as session:
                # Index sur les clients
                session.run("CREATE INDEX IF NOT EXISTS FOR (c:Client) ON (c.id)")
                logger.info("✓ Index créés sur les nœuds Client")
        except Neo4jError as e:
            logger.warning(f"Attention : {e}")

    def ingest_transactions(self, csv_path: Path, chunk_size: int = 10000):
        """
        Ingère les transactions par blocs pour optimiser la mémoire.
        
        Args:
            csv_path: Chemin du fichier CSV
            chunk_size: Nombre de lignes par bloc
        """
        logger.info(f"Démarrage de l'ingestion (chunk_size={chunk_size:,})...")
        
        total_inserted = 0
        chunk_count = 0

        try:
            # Lire le CSV par blocs
            for chunk in pd.read_csv(csv_path, chunksize=chunk_size, dtype={
                'nameOrig': str,
                'nameDest': str,
                'amount': float,
                'type': str,
                'step': int,
                'isFraud': int
            }):
                # Nettoyer les données
                chunk = chunk.dropna(subset=['nameOrig', 'nameDest'])
                
                if chunk.empty:
                    continue

                # Préparer le batch pour Cypher
                batch = chunk[['nameOrig', 'nameDest', 'amount', 'type', 'step', 'isFraud']].values.tolist()

                # Insérer avec UNWIND pour optimiser
                self._insert_batch(batch)

                chunk_count += 1
                total_inserted += len(batch)
                
                # Afficher la progression tous les 10 blocs
                if chunk_count % 10 == 0:
                    logger.info(f"  ⏳ {total_inserted:,} transactions insérées...")

            logger.info(f"✓ Ingestion terminée : {total_inserted:,} transactions au total")

        except Exception as e:
            logger.error(f"✗ Erreur lors de l'ingestion : {e}")
            raise

    def _insert_batch(self, batch: list):
        """
        Insère un batch de transactions avec une requête Cypher optimisée.
        
        Args:
            batch: Liste des transactions à insérer
        """
        cypher_query = """
        UNWIND $batch AS row
        MERGE (source:Client {id: row[0]})
        MERGE (destination:Client {id: row[1]})
        CREATE (source)-[:A_FAIT_TRANSACTION {
            amount: row[2],
            type: row[3],
            step: row[4],
            isFraud: row[5]
        }]->(destination)
        """
        
        try:
            with self.driver.session() as session:
                session.run(cypher_query, batch=batch)
        except Neo4jError as e:
            logger.error(f"✗ Erreur lors de l'insertion du batch : {e}")
            raise

    def check_data_exists(self) -> bool:
        """
        Vérifie si les données sont déjà chargées dans Neo4j.
        
        Returns:
            bool: True si les données existent, False sinon
        """
        try:
            with self.driver.session() as session:
                result = session.run("MATCH (c:Client) RETURN count(c) as count")
                client_count = result.single()["count"]
                return client_count > 0
        except:
            return False

    def compute_statistics(self):
        """Affiche les statistiques post-ingestion."""
        try:
            with self.driver.session() as session:
                # Nombre de clients (nœuds)
                result = session.run("MATCH (c:Client) RETURN count(c) as count")
                client_count = result.single()["count"]

                # Nombre de relations
                result = session.run("MATCH ()-[r:A_FAIT_TRANSACTION]->() RETURN count(r) as count")
                relationship_count = result.single()["count"]

                # Nombre de transactions frauduleuses
                result = session.run(
                    "MATCH ()-[r:A_FAIT_TRANSACTION {isFraud: 1}]->() RETURN count(r) as count"
                )
                fraud_count = result.single()["count"]

                # Statistiques supplémentaires
                result = session.run("""
                    MATCH ()-[r:A_FAIT_TRANSACTION]->()
                    RETURN 
                        sum(r.amount) as total_amount,
                        avg(r.amount) as avg_amount,
                        max(r.amount) as max_amount,
                        min(r.amount) as min_amount
                """)
                stats = result.single()

                # Affichage
                logger.info("\n" + "="*60)
                logger.info("STATISTIQUES POST-INGESTION")
                logger.info("="*60)
                logger.info(f"Nombre total de clients (nœuds)        : {client_count:,}")
                logger.info(f"Nombre total de transactions (relations): {relationship_count:,}")
                logger.info(f"Transactions frauduleuses (isFraud=1)  : {fraud_count:,}")
                logger.info(f"Taux de fraude                          : {100*fraud_count/relationship_count:.2f}%")
                logger.info("-"*60)
                logger.info(f"Montant total transféré                 : ${stats['total_amount']:,.2f}")
                logger.info(f"Montant moyen par transaction           : ${stats['avg_amount']:,.2f}")
                logger.info(f"Montant min/max                         : ${stats['min_amount']:,.2f} / ${stats['max_amount']:,.2f}")
                logger.info("="*60 + "\n")

        except Neo4jError as e:
            logger.error(f"✗ Erreur lors du calcul des statistiques : {e}")
            raise

    def detect_fraud_communities(self):
        """
        Détecte les communautés frauduleuses avec l'algorithme Louvain.
        Utilise NetworkX pour l'analyse optimisée.
        """
        logger.info("\n" + "="*60)
        logger.info("DÉTECTION DE COMMUNAUTÉS FRAUDULEUSES (GraphML)")
        logger.info("="*60)

        try:
            with self.driver.session() as session:
                # Étape 1 : Charger le graphe depuis Neo4j (sample de 200k transactions)
                logger.info("📥 Chargement du graphe depuis Neo4j...")
                result = session.run("""
                    MATCH (source)-[r:A_FAIT_TRANSACTION]->(dest)
                    RETURN source.id as source, dest.id as destination, 
                           r.amount as amount, r.isFraud as isFraud
                    LIMIT 200000
                """)
                
                G = nx.DiGraph()
                fraud_transactions = 0
                
                for record in result:
                    source = record["source"]
                    dest = record["destination"]
                    fraud = record["isFraud"]
                    
                    G.add_edge(source, dest, fraud=fraud)
                    if fraud == 1:
                        fraud_transactions += 1
                
                logger.info(f"✓ Graphe chargé : {G.number_of_nodes()} nœuds, {G.number_of_edges()} arêtes")
                logger.info(f"  Transactions frauduleuses dans le sample : {fraud_transactions}")

                # Étape 2 : Convertir en graphe non-dirigé pour Louvain
                logger.info("\n🔄 Conversion en graphe non-dirigé pour l'algorithme Louvain...")
                G_undirected = G.to_undirected()
                
                # Étape 3 : Détection de communautés avec l'algorithme Louvain
                logger.info("🔍 Détection de communautés (Algorithme Louvain)...")
                try:
                    import community as community_louvain
                except ImportError:
                    logger.warning("⚠️ 'python-louvain' non installé. Installation...")
                    os.system("pip install python-louvain")
                    import community as community_louvain
                
                partition = community_louvain.best_partition(G_undirected)
                modularity = community_louvain.modularity(partition, G_undirected)
                
                logger.info(f"✓ Détection terminée : {len(set(partition.values()))} communautés détectées")
                logger.info(f"  Modularité : {modularity:.4f}")

                # Étape 4 : Analyser les communautés pour la fraude
                logger.info("\n📊 Analyse des communautés frauduleuses...")
                communities = defaultdict(lambda: {"nodes": [], "fraud": 0, "total": 0, "amount": 0})
                
                for node, community_id in partition.items():
                    communities[community_id]["nodes"].append(node)
                
                # Analyser les transactions par communauté
                result = session.run("""
                    MATCH (source)-[r:A_FAIT_TRANSACTION]->(dest)
                    WHERE source.id IN $nodes
                    RETURN source.id as source, dest.id as destination, r.isFraud as isFraud, r.amount as amount
                """, nodes=list(partition.keys()))
                
                for record in result:
                    source = record["source"]
                    if source in partition:
                        comm_id = partition[source]
                        communities[comm_id]["total"] += 1
                        communities[comm_id]["amount"] += record["amount"]
                        if record["isFraud"] == 1:
                            communities[comm_id]["fraud"] += 1

                # Étape 5 : Afficher les résultats
                logger.info("\n" + "-"*60)
                logger.info("TOP 10 COMMUNAUTÉS SUSPECTES (Par taux de fraude)")
                logger.info("-"*60)
                
                # Trier par taux de fraude décroissant
                sorted_communities = sorted(
                    communities.items(),
                    key=lambda x: (x[1]["fraud"] / x[1]["total"] if x[1]["total"] > 0 else 0),
                    reverse=True
                )
                
                suspicious_communities = []
                for idx, (comm_id, data) in enumerate(sorted_communities[:10], 1):
                    if data["total"] > 0:
                        fraud_rate = 100 * data["fraud"] / data["total"]
                        suspicious_communities.append({
                            "community_id": comm_id,
                            "rank": idx,
                            "size": len(data["nodes"]),
                            "transactions": data["total"],
                            "fraud_count": data["fraud"],
                            "fraud_rate": fraud_rate,
                            "total_amount": data["amount"]
                        })
                        
                        logger.info(f"\n{idx}. 🔴 Communauté {comm_id}")
                        logger.info(f"   Taille : {len(data['nodes'])} clients")
                        logger.info(f"   Transactions : {data['total']}")
                        logger.info(f"   Fraudes détectées : {data['fraud']}")
                        logger.info(f"   Taux de fraude : {fraud_rate:.2f}%")
                        logger.info(f"   Montant total : ${data['amount']:,.2f}")
                
                logger.info("\n" + "="*60)
                
                # Exporter les résultats
                self._export_communities(suspicious_communities)
                
                return suspicious_communities

        except Exception as e:
            logger.error(f"✗ Erreur lors de la détection : {e}")
            raise

    def _export_communities(self, communities: list):
        """Exporte les communautés frauduleuses en JSON."""
        try:
            export_path = Path("C:/FraudDetectionPipeline/fraud_communities.json")
            with open(export_path, 'w') as f:
                json.dump(communities, f, indent=2)
            logger.info(f"\n💾 Résultats exportés : {export_path}")
        except Exception as e:
            logger.warning(f"⚠️ Impossible d'exporter : {e}")

    def close(self):
        """Ferme la connexion au driver Neo4j."""
        if self.driver:
            self.driver.close()
            logger.info("✓ Connexion Neo4j fermée")

    def run(self):
        """Exécute le pipeline complet."""
        try:
            # Étape 1 : Connexion
            self.connect()

            # Étape 2 : Vérifier si les données existent déjà
            if self.check_data_exists():
                logger.info("✓ Les données sont déjà chargées dans Neo4j")
                logger.info("⏭️  Passage directement à l'analyse...\n")
            else:
                logger.info("📥 Données non trouvées. Téléchargement et ingestion...\n")
                
                # Étape 3 : Télécharger le dataset
                dataset_path = self.download_dataset()

                # Étape 4 : Trouver le fichier CSV
                csv_path = self.find_csv_file(dataset_path)

                # Étape 5 : Créer les indexes
                self.create_indexes()

                # Étape 6 : Ingérer les données
                self.ingest_transactions(csv_path)

            # Étape 7 : Statistiques
            self.compute_statistics()

            # Étape 8 : Détection de communautés frauduleuses
            self.detect_fraud_communities()

            logger.info("✓ Pipeline exécuté avec succès !")

        except Exception as e:
            logger.error(f"✗ Erreur critique : {e}")
            sys.exit(1)
        finally:
            self.close()


def main():
    """Point d'entrée du script."""
    
    # Configuration Neo4j (à adapter selon votre installation)
    NEO4J_URI = "neo4j://127.0.0.1:7687"
    NEO4J_USER = "neo4j"
    NEO4J_PASSWORD = "password"  # À remplacer par votre mot de passe

    logger.info("="*60)
    logger.info("PIPELINE DE DÉTECTION DE FRAUDE AVEC NEO4J")
    logger.info("="*60 + "\n")

    pipeline = FraudDetectionPipeline(NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD)
    pipeline.run()


if __name__ == "__main__":
    main()
