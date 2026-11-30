# ImmoInsight · Prix de l'immobilier dans la Silicon Valley

Tableau de bord Streamlit du TP de Web Scraping (ISSEA · ISE3 · filière DSM).

- **Collecte** : 3 018 annonces century21.com sur 20 villes, avec Selenium (plusieurs pages par ville).
- **Nettoyage** : prix, surface, ville, quartier (code postal), type de bien (maison ou appartement).
- **Modèle** : forêt aléatoire sur le logarithme du prix (erreur moyenne d'environ 29 % sur des annonces non vues).
- **Tableau de bord** : marché par ville et par quartier, estimation du prix d'un bien.

Lancement en local :

```
pip install -r requirements.txt
streamlit run app.py
```
