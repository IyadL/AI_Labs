# TP6 (bonus) — Interroger une base SQL et un PDF avec un agent : SQL et RAG, avec LangChain et Hugging Face

## Introduction générale

### Pourquoi ce TP ?

Un modèle de langage ne connaît que ce qu'il a vu pendant son entraînement. Il ne connaît ni **votre** base de données, ni **votre** règlement intérieur. Ce TP montre deux façons de lui donner accès à vos données, en les branchant sous forme d'outils (tools) :

- **SQL** : l'agent écrit une requête, l'exécute sur une base de données (`Chinook.db`), puis répond avec le résultat. C'est adapté aux données **structurées** (tables, colonnes, chiffres).
- **RAG** (*Retrieval-Augmented Generation*, génération augmentée par la recherche) : l'agent retrouve les passages utiles d'un document (un PDF), puis répond d'après ces passages. C'est adapté aux données **non structurées** (texte libre).

Comme dans les TP précédents, les modèles sont des modèles open source de Hugging Face exécutés sur votre machine. Rappel du TP2 : avec un modèle local, l'appel d'outil automatique de `create_agent` ne fonctionne pas (`tool_calls` reste vide). Vous réutiliserez donc la boucle d'agent écrite à la main. Les embeddings (Partie 2) sont aussi calculés en local : aucune clé OpenAI n'est nécessaire.

### Les fichiers du TP

Les deux fichiers sont déjà présents dans le même dossier que votre notebook :

- la base de données SQLite **Chinook** (un fichier `.db`) ;
- le **PDF** (le règlement intérieur d'une entreprise fictive).

Les noms de fichiers se règlent dans deux variables, au début du notebook (Q0.3). Écrivez-y **exactement** le nom de vos fichiers : sous Linux, `Chinook.db` et `chinook.db` sont deux noms différents.

### Définitions

**C'est quoi SQL ?** SQL est le langage qui permet d'interroger une base de données relationnelle. Une base contient des **tables** (comme des feuilles de tableur), avec des **colonnes** et des **lignes**.

```sql
SELECT Name FROM Artist LIMIT 3;     -- les 3 premiers noms de la table Artist
```

**C'est quoi SQLite ?** C'est une base de données contenue dans **un seul fichier** (extension `.db`). Elle ne demande aucun serveur à installer.

**C'est quoi Chinook ?** C'est une base d'exemple qui représente une boutique de musique en ligne : artistes (`Artist`), albums (`Album`), morceaux (`Track`), clients (`Customer`), factures (`Invoice`) et lignes de facture (`InvoiceLine`). Les tables sont reliées par des identifiants (par exemple `Album.ArtistId` renvoie vers `Artist.ArtistId`). Relier deux tables s'appelle une **jointure** (`JOIN`).

**C'est quoi un embedding ?** C'est une liste de nombres (un vecteur) qui représente le **sens** d'un texte. Deux textes qui parlent de la même chose ont des vecteurs proches, même s'ils n'ont aucun mot en commun (« vacation » et « annual leave »).

**C'est quoi un chunk ?** Un chunk est un **morceau** de document. On découpe un long PDF en morceaux de taille limitée, pour ne retrouver et ne donner au modèle que les passages utiles. Le **chevauchement** (*overlap*) fait partager quelques caractères entre deux morceaux voisins, pour ne pas couper une idée en deux.

**C'est quoi un *vector store* ?** C'est une base qui stocke des chunks avec leur embedding, et qui sait retrouver les chunks dont l'embedding est le plus proche de celui d'une question. `InMemoryVectorStore` garde tout en mémoire vive.

**C'est quoi la similarité cosinus ?** C'est une mesure de proximité entre deux vecteurs : proche de 1 si les vecteurs pointent dans la même direction (sens proche), proche de 0 si les sens n'ont rien à voir.

### SQL ou RAG ?

| | Outil SQL | Outil RAG |
|---|---|---|
| Données | Tables, colonnes, chiffres | Texte libre (PDF, pages web) |
| Ce que fait l'outil | Exécute une requête écrite par le modèle | Retrouve les passages les plus proches de la question |
| Ce que doit savoir le modèle | Le schéma de la base et le langage SQL | Poser une question claire |
| Point faible | Le modèle peut écrire une requête fausse | La recherche peut ramener un mauvais passage |
| Exemple | « Quel artiste a vendu le plus de morceaux ? » | « Combien de jours de congés la première année ? » |

### Objectifs

À la fin du TP, vous saurez :

1. Connecter une base SQLite avec LangChain et lire son schéma.
2. Écrire un outil SQL en lecture seule, qui renvoie les erreurs au modèle.
3. Charger un PDF, le découper en chunks et calculer des embeddings en local.
4. Construire un *vector store* et retrouver les passages proches d'une question.
5. Brancher ces deux sources de données à un agent local, et comparer avec ou sans outil.

### Organisation du TP

| Partie | Thème |
|---|---|
| 0 | Préparation : environnement, token, modèle, boucle d'agent |
| 1 | Un agent qui interroge une base SQL |
| 2 | Un agent qui interroge un PDF (RAG) |
| 3 | Bilan |

### Schéma d'ensemble

```
question
---
agent (modèle local + system prompt + outils)
---
outil SQL : requête sur Chinook.db        outil RAG : recherche dans le PDF
---
résultat de l'outil
---
réponse
```

### Modèles utilisés

- Modèle de langage : `Qwen/Qwen2.5-0.5B-Instruct`. Test facultatif si votre PC le permet : `Qwen/Qwen2.5-1.5B-Instruct`, plus fiable pour écrire du SQL.
- Modèle d'embeddings : `sentence-transformers/all-MiniLM-L6-v2` (petit, rapide, pour l'anglais). Pour un PDF en français, utilisez plutôt `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`.

Vérifiez sur le Hub que ces noms existent encore avant le TP.

---

## Partie 0 — Préparation

### Q0.1 — Installer les bibliothèques

```
pip install langchain langchain-huggingface langchain-community langchain-text-splitters langgraph transformers torch accelerate sqlalchemy pypdf sentence-transformers numpy
```

Indication : utilisez le même environnement virtuel que pour les TP précédents.

Résultat attendu : `pip list` affiche `langchain-community`, `sqlalchemy`, `pypdf` et `sentence-transformers`.

### Q0.2 — Renseigner le token

Écrivez votre token Hugging Face directement dans la première cellule du notebook. Attention : ce token est personnel, ne partagez jamais un notebook qui le contient.

```python
import os

HF_TOKEN = "hf_xxxxxxxxxxxxxxxx"      # TODO : votre token Hugging Face
os.environ["HF_TOKEN"] = HF_TOKEN
```

Résultat attendu : la cellule s'exécute sans erreur et n'affiche rien.

### Q0.3 — Nommer vos fichiers

Écrivez le nom exact de vos deux fichiers, puis vérifiez qu'ils existent dans le dossier du notebook.

```python
DB_PATH = "..."      # TODO : nom du fichier de la base, par exemple "Chinook.db"
PDF_PATH = "..."     # TODO : nom du fichier PDF, par exemple "acmecorp-employee-handbook.pdf"

print(os.path.exists(DB_PATH), os.path.exists(PDF_PATH))
```

Indication : `os.path.exists(...)` renvoie `True` si le fichier est trouvé dans le dossier courant. `os.listdir(".")` liste le contenu du dossier.

Résultat attendu : `True True`.

### Q0.4 — Charger le modèle

```python
from langchain_huggingface import HuggingFacePipeline, ChatHuggingFace

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

llm = HuggingFacePipeline.from_model_id(
    model_id=...,                 # TODO : utiliser MODEL_ID
    task="text-generation",
    pipeline_kwargs={
        "max_new_tokens": 256,
        "return_full_text": False,
        "do_sample": False,       # réponses reproductibles
    },
)
model = ...                       # TODO : ChatHuggingFace(llm=llm)
```

Indication : `ChatHuggingFace` reçoit le pipeline dans son argument `llm`.

Résultat attendu : pas d'erreur. `type(model)` affiche `ChatHuggingFace`.

### Q0.5 — La boucle d'agent (reprise du TP2)

Vous réutilisez la boucle manuelle du TP2, rendue générique : elle reçoit le dictionnaire des outils et le *system prompt*. Recopiez-la telle quelle, et relisez-la pour vous rappeler son fonctionnement (voir aussi le rôle de `max_steps` au TP4).

```python
import json
import re
from langchain.messages import HumanMessage, SystemMessage, AIMessage

def parse_tool_call(text):
    """
    Cherche une demande d'outil dans le texte écrit par le modèle.

    Args:
        text: str, réponse du modèle

    Returns:
        dict de la forme {"tool": str, "args": dict}, ou None si aucune demande valide
    """
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if isinstance(data, dict) and "tool" in data and "args" in data:
        return data
    return None

def run_agent(question, tools, system_prompt, max_steps=3):
    """
    Boucle d'agent avec des outils LangChain.

    Args:
        question: str, question de l'utilisateur
        tools: dict {nom: outil}, outils disponibles
        system_prompt: str, consignes données au modèle
        max_steps: int, nombre maximal de tours

    Returns:
        str, réponse finale
    """
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=question)]
    for step in range(max_steps):
        text = model.invoke(messages).content
        print(f"[tour {step}] modèle : {text}")
        call = parse_tool_call(text)
        if call is None:
            return text
        if call["tool"] not in tools:
            result = f"Error: unknown tool '{call['tool']}'"
        else:
            result = str(tools[call["tool"]].invoke(call["args"]))[:1500]
        print(f"[tour {step}] outil {call['tool']} : {result}")
        messages.append(AIMessage(content=text))
        messages.append(HumanMessage(
            content=f"Tool result: {result}. Now answer the user's question."))
    return "Stopped: max_steps reached"
```

Résultat attendu : la fonction se définit sans erreur.

---

## Partie 1 — Un agent qui interroge une base SQL

**Objectif.** Donner à l'agent un outil qui exécute des requêtes SQL sur Chinook, et observer ce qu'un petit modèle sait en faire.

**Notions utilisées :**

- **`SQLDatabase`** : classe de `langchain-community` qui se connecte à une base et sait exécuter des requêtes, lister les tables et décrire leur schéma.
- **URI de connexion** : adresse de la base. Pour un fichier SQLite local : `sqlite:///nom_du_fichier.db` (trois barres, puis le chemin relatif).
- **`db.run(requête)`** : exécute la requête et renvoie le résultat sous forme de texte.
- **`db.get_table_info([...])`** : renvoie le schéma des tables demandées (colonnes, types, quelques lignes d'exemple). Le modèle en a besoin pour écrire une requête correcte : il ne voit pas la base.

**Démarche.**

1. Se connecter et explorer la base.
2. Écrire une requête à la main.
3. En faire un outil, en lecture seule.
4. Donner le schéma au modèle, et l'interroger.

### Q1.1 — Se connecter à la base

Connectez-vous à la base, puis affichez le dialecte SQL et la liste des tables.

```python
from langchain_community.utilities import SQLDatabase

db = SQLDatabase.from_uri(f"sqlite:///{...}")      # TODO : DB_PATH
print(db.dialect)
print(db.get_usable_table_names())
```

Indication : l'URI s'écrit `sqlite:///` suivi du nom du fichier, ici la variable `DB_PATH`.

Résultat attendu : `sqlite`, puis une liste de tables qui contient `Album`, `Artist`, `Customer`, `Invoice`, `InvoiceLine` et `Track` (entre autres).

### Q1.2 — Explorer la base

Affichez les 10 premières lignes de la table `Artist`, puis le schéma des tables `Artist` et `Album`.

```python
print(db.run(...))                                   # TODO : "SELECT * FROM Artist LIMIT 10"
print(db.get_table_info([...]))                      # TODO : ["Artist", "Album"]
```

Question : quelle colonne relie un album à son artiste ?

Indication : `db.run` prend la requête sous forme de chaîne de caractères. `get_table_info` prend une liste de noms de tables.

Résultat attendu : une liste de couples (identifiant, nom d'artiste), puis les définitions des deux tables. `Album` contient une colonne `ArtistId` qui renvoie vers `Artist`.

### Q1.3 — Écrire une requête à la main

Avant de laisser le modèle écrire du SQL, écrivez vous-même la requête qui répond à : « Quel est l'artiste dont le nom commence par `S` et qui a le plus de morceaux vendus ? » Ici, « le plus populaire » veut dire « le plus de morceaux vendus » (somme des `Quantity` dans `InvoiceLine`).

```python
query = """
SELECT ...
"""
print(db.run(query))
```

Indication : il faut enchaîner des jointures : `Artist` vers `Album` (`ArtistId`), puis `Album` vers `Track` (`AlbumId`), puis `Track` vers `InvoiceLine` (`TrackId`). Filtrez avec `WHERE Artist.Name LIKE 'S%'`, regroupez avec `GROUP BY`, triez avec `ORDER BY ... DESC` et gardez une ligne avec `LIMIT 1`.

Résultat attendu : une seule ligne, avec le nom de l'artiste et le nombre de morceaux vendus.

### Q1.4 — Écrire l'outil SQL

Écrivez l'outil `sql_query`. Il refuse tout ce qui n'est pas un `SELECT` (le modèle ne doit jamais modifier la base), et il **renvoie l'erreur au modèle** au lieu de planter, pour que le modèle puisse corriger sa requête.

```python
from langchain.tools import tool

@tool
def sql_query(query: str) -> str:
    """Obtain information from the database using a SQL SELECT query."""
    if not query.strip().lower().startswith("select"):
        return "Error: only SELECT queries are allowed"
    try:
        return ...        # TODO : db.run(query)
    except Exception as e:
        return f"Error: {e}"

print(sql_query.invoke({"query": "SELECT * FROM Artist LIMIT 3"}))
print(sql_query.invoke({"query": "SELECT * FROM Artists LIMIT 3"}))
print(sql_query.invoke({"query": "DELETE FROM Artist"}))
```

Question : pourquoi utilise-t-on ici un `try/except`, alors qu'on l'évite d'habitude ?

Indication : une table qui n'existe pas (`Artists`) provoque une exception dans `db.run`. Voulez-vous que le programme s'arrête, ou que le modèle voie le message d'erreur ?

Résultat attendu : le premier appel renvoie trois artistes ; le deuxième renvoie un message qui commence par `Error:` (table inconnue) ; le troisième renvoie `Error: only SELECT queries are allowed`. Le `try/except` est justifié ici : le message d'erreur est une information utile pour le modèle.

### Q1.5 — Préparer le *system prompt*

Un petit modèle n'invente pas les noms de tables et de colonnes : il faut les lui donner. Construisez le *system prompt* avec le schéma des tables utiles.

```python
schema = db.get_table_info(["Artist", "Album", "Track", "InvoiceLine"])

sql_tools = {"sql_query": sql_query}

sql_system_prompt = f"""
You are a data assistant. You answer questions using a SQLite database.

Database schema:
{schema}

To query the database, answer ONLY with one JSON object on one line, like:
{{"tool": "sql_query", "args": {{"query": "<SQL SELECT query>"}}}}
Use only the tables and columns of the schema. After you get the result, answer in one sentence.

Example:
User: How many artists are in the database?
Assistant: {{"tool": "sql_query", "args": {{"query": "SELECT COUNT(*) FROM Artist"}}}}
"""
print(len(sql_system_prompt))
```

Indication : le schéma est déjà généré par `get_table_info`, il n'y a rien à écrire.

Résultat attendu : un nombre de caractères de l'ordre de quelques milliers.

### Q1.6 — Interroger l'agent

Posez d'abord une question simple, puis la question de la Q1.3.

```python
print(run_agent("How many artists are in the database?", sql_tools, sql_system_prompt))

question = "Who is the most popular artist beginning with 'S' in this database?"
print(run_agent(question, sql_tools, sql_system_prompt))
```

Indication : suivez les messages « [tour ...] » pour lire la requête SQL écrite par le modèle.

Résultat attendu : la question simple donne en général un `COUNT(*)` correct. Pour la seconde question, un petit modèle peut se tromper : jointure oubliée, mauvaise colonne, mauvais regroupement ou erreur de syntaxe. Notez la requête produite.

### Q1.7 — Question ouverte : analyser et améliorer

Comparez la requête du modèle (Q1.6) à la vôtre (Q1.3) : la réponse est-elle la même ? Si ce n'est pas le cas, expliquez l'erreur. Puis proposez, et testez, au moins deux changements pour améliorer le résultat.

Indication : pensez au *system prompt* (un exemple de requête avec jointures, une consigne sur la définition de « populaire »), au nombre de tours (`max_steps`), et au modèle (`Qwen/Qwen2.5-1.5B-Instruct`, ou une variante spécialisée dans le code si votre machine le permet).

Résultat attendu : une réponse écrite de quelques lignes, qui indique l'erreur observée, les changements testés et leur effet. Un exemple complet de requête avec les jointures, ajouté au *system prompt*, est en général le changement le plus efficace.

---

## Partie 2 — Un agent qui interroge un PDF (RAG)

**Objectif.** Donner à l'agent un outil qui retrouve les passages utiles d'un PDF, et montrer que ses réponses s'appuient alors sur le document.

**Notions utilisées :**

- **`PyPDFLoader`** : lit un PDF et renvoie une liste de `Document`, un par page. Chaque `Document` a un texte (`page_content`) et des métadonnées (`metadata`, par exemple le numéro de page).
- **`RecursiveCharacterTextSplitter`** : découpe les documents en chunks de taille maximale `chunk_size` caractères, avec `chunk_overlap` caractères communs entre deux chunks voisins.
- **`HuggingFaceEmbeddings`** : calcule des embeddings avec un modèle Hugging Face exécuté en local.
- **`InMemoryVectorStore`** : *vector store* en mémoire. `add_documents` y range les chunks, `similarity_search(question, k=...)` renvoie les `k` chunks les plus proches.

**Démarche.**

1. Charger et découper le PDF.
2. Comprendre les embeddings et la similarité.
3. Indexer les chunks dans un *vector store*.
4. En faire un outil, puis comparer l'agent avec et sans outil.

### Q2.1 — Charger le PDF

```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader(...)          # TODO : PDF_PATH
data = loader.load()

print(type(data), len(data))
print(data[0].metadata)
print(data[0].page_content[:300])
```

Indication : `PyPDFLoader` prend le chemin du fichier. `load()` renvoie une liste.

Résultat attendu : une liste de plusieurs éléments (une page chacun), des métadonnées qui contiennent le nom du fichier et le numéro de page, et le début du texte de la première page.

### Q2.2 — Découper en chunks

Découpez les pages en chunks de 1000 caractères au maximum, avec 200 caractères de chevauchement.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=...,                # TODO : 1000
    chunk_overlap=...,             # TODO : 200
    add_start_index=True,          # ajoute la position du chunk dans la page, dans les métadonnées
)
all_splits = text_splitter.split_documents(data)

print(len(all_splits))
print(all_splits[1].metadata)
print(max(len(c.page_content) for c in all_splits))
```

Question : pourquoi y a-t-il plus de chunks que de pages ? À quoi sert le chevauchement ?

Indication : une page contient souvent plus de 1000 caractères. Le chevauchement évite qu'une phrase soit coupée entre deux chunks sans que l'un des deux la contienne en entier.

Résultat attendu : un nombre de chunks supérieur au nombre de pages ; des métadonnées avec `start_index` ; un maximum inférieur ou égal à 1000.

### Q2.3 — Calculer un embedding

Chargez le modèle d'embeddings, puis calculez l'embedding de la phrase « How many vacation days do I get? ».

```python
from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

vector = ...                       # TODO : embeddings.embed_query("How many vacation days do I get?")
print(type(vector), len(vector))
print(vector[:5])
```

Indication : `embed_query` prend un texte et renvoie une liste de nombres. Le premier appel télécharge le modèle depuis le Hub.

Résultat attendu : une liste de 384 nombres décimaux pour ce modèle (la dimension dépend du modèle).

### Q2.4 — Mesurer la proximité de sens

Écrivez la fonction `cosine`, puis comparez trois phrases : deux qui parlent des congés avec des mots différents, et une hors sujet.

```python
import numpy as np

def cosine(a, b):
    """
    Similarité cosinus entre deux vecteurs.

    Args:
        a: liste de float, vecteur de dimension 384
        b: liste de float, vecteur de dimension 384

    Returns:
        float, entre -1 et 1 (proche de 1 : sens proche)
    """
    a, b = np.array(a), np.array(b)
    return float(...)              # TODO : produit scalaire de a et b, divisé par le produit de leurs normes

q1 = embeddings.embed_query("How many vacation days do I get?")
q2 = embeddings.embed_query("What is the annual leave policy?")
q3 = embeddings.embed_query("The cat is sleeping on the sofa.")

print("q1 / q2 :", cosine(q1, q2))
print("q1 / q3 :", cosine(q1, q3))
```

Question : laquelle des deux comparaisons donne le score le plus élevé, et pourquoi ?

Indication : le produit scalaire s'écrit `a @ b` ou `np.dot(a, b)`, la norme `np.linalg.norm(a)`.

Résultat attendu : `q1 / q2` est nettement plus élevé que `q1 / q3`, bien que les deux premières phrases aient peu de mots en commun : l'embedding capture le sens, pas les mots.

### Q2.5 — Construire le *vector store*

Créez le *vector store* avec vos embeddings, puis ajoutez tous les chunks.

```python
from langchain_core.vectorstores import InMemoryVectorStore

vector_store = InMemoryVectorStore(...)            # TODO : embeddings
ids = vector_store.add_documents(documents=...)    # TODO : all_splits

print(len(ids))
```

Indication : le calcul des embeddings de tous les chunks peut prendre quelques dizaines de secondes.

Résultat attendu : `len(ids)` est égal au nombre de chunks de la Q2.2.

### Q2.6 — Rechercher les passages proches

Cherchez les 3 passages les plus proches de la question « How many days of vacation does an employee get in their first year? ».

```python
question = "How many days of vacation does an employee get in their first year?"
results = vector_store.similarity_search(question, k=...)      # TODO : 3

for r in results:
    print(r.metadata.get("page"), "|", r.page_content[:200].replace("\n", " "))
```

Question : le premier résultat contient-il la réponse ?

Indication : `k` est le nombre de chunks à renvoyer. Lisez le texte du premier résultat en entier avec `print(results[0].page_content)`.

Résultat attendu : le premier passage parle des congés payés. Si ce n'est pas le cas, regardez les suivants.

### Q2.7 — Écrire l'outil RAG

Écrivez l'outil `search_handbook`, qui renvoie le texte des 2 passages les plus proches.

```python
@tool
def search_handbook(query: str) -> str:
    """Search the employee handbook for information."""
    results = vector_store.similarity_search(query, k=2)
    return "\n---\n".join(...)         # TODO : le texte (page_content) de chaque résultat

rag_tools = {"search_handbook": search_handbook}

rag_system_prompt = """
You are a helpful assistant that answers questions about the employee handbook.
To search the handbook, answer ONLY with one JSON object on one line, like:
{"tool": "search_handbook", "args": {"query": "<short search query>"}}
After you get the result, answer in one or two sentences, using ONLY the result.

Example:
User: How many sick days do I have?
Assistant: {"tool": "search_handbook", "args": {"query": "sick days"}}
"""

print(search_handbook.invoke({"query": "vacation days first year"})[:300])
```

Indication : `"\n---\n".join(liste_de_textes)` assemble une liste de chaînes. Une compréhension de liste donne la liste : `[r.page_content for r in results]`.

Résultat attendu : le début d'un passage du règlement qui parle des congés.

### Q2.8 — Comparer avec et sans outil

Posez la même question à l'agent, puis directement au modèle sans outil.

```python
question = "How many days of vacation does an employee get in their first year?"

print("--- avec outil ---")
print(run_agent(question, rag_tools, rag_system_prompt))

print("--- sans outil ---")
print(model.invoke([HumanMessage(content=question)]).content)
```

Question : laquelle des deux réponses est fidèle au PDF ? Comment le vérifiez-vous ?

Indication : comparez le nombre de jours donné par chaque réponse avec le texte du passage trouvé à la Q2.6.

Résultat attendu : la réponse avec outil reprend le nombre de jours du PDF. La réponse sans outil donne un nombre plausible mais inventé : le modèle ne connaît pas ce document.

### Q2.9 — Question ouverte : régler le découpage et la recherche

Étudiez l'effet de deux réglages sur la qualité de la recherche : la taille des chunks (`chunk_size`, par exemple 200, 1000 et 3000) et le nombre de passages renvoyés (`k`, par exemple 1, 2 et 5). Pour chaque réglage, reconstruisez les chunks et le *vector store*, puis relancez la Q2.6 avec la même question.

Rédigez une réponse courte qui indique :

1. ce que vous avez modifié et mesuré (nombre de chunks, contenu du premier passage, présence de la réponse) ;
2. l'effet d'un chunk trop petit, et d'un chunk trop grand ;
3. le réglage que vous retenez, et pourquoi ;
4. une question pour laquelle la recherche ramène un mauvais passage, avec votre explication.

Indication : un chunk trop petit peut couper la réponse ; un chunk trop grand mélange plusieurs sujets et remplit la fenêtre de contexte du petit modèle. Pour la dernière question, essayez une question dont la réponse se trouve en plusieurs endroits du PDF, ou une question qui n'a pas de réponse dans le PDF.

Résultat attendu : une réponse écrite avec un petit tableau de vos essais.

---

## Partie 3 — Bilan

### Q3.1 — Tableau récapitulatif

Complétez le tableau d'après vos observations.

| Source | Outil | Ce que le modèle doit produire | Réussite avec Qwen 0.5B ? | Erreur observée |
|---|---|---|---|---|
| Base Chinook | `sql_query` | ... | ... | ... |
| PDF | `search_handbook` | ... | ... | ... |

Indication : remplissez la colonne « Réussite » avec oui, non ou en partie, d'après vos essais.

Résultat attendu : base Chinook : une requête SQL, souvent en partie (requêtes simples correctes, jointures fragiles) ; PDF : une requête de recherche courte, plus souvent oui, car la difficulté est dans l'outil (les embeddings), pas dans le modèle de langage.

### Q3.2 — Conclure

Expliquez pourquoi le RAG est généralement plus facile qu'un outil SQL pour un petit modèle. Donnez un exemple de question pour laquelle il faut absolument SQL (un calcul, un classement), et un exemple pour laquelle il faut absolument le RAG (un texte à retrouver).

Indication : dans un cas, le modèle doit écrire un programme (SQL) ; dans l'autre, il formule seulement une recherche.

Résultat attendu : une conclusion écrite d'une dizaine de lignes.

---

## Pour aller plus loin

- Ajouter l'outil SQL et l'outil RAG dans le **même** agent, et lui poser une question qui demande de choisir.
- Remplacer l'outil RAG par un serveur MCP (TP4).
- Afficher la page du PDF d'où vient la réponse, avec `r.metadata["page"]`.
- Comparer les deux modèles d'embeddings (anglais et multilingue) sur un PDF en français.
- Transformer le retour du modèle SQL en tableau lisible (avec `pandas.read_sql`).

---

## Annexe — Fonctions et objets utilisés

| Élément | Définition | Exemple |
|---|---|---|
| `SQLDatabase.from_uri(uri)` | Connecte une base de données à partir de son adresse. | `SQLDatabase.from_uri("sqlite:///Chinook.db")` |
| `db.run(requête)` | Exécute une requête SQL et renvoie le résultat en texte. | `db.run("SELECT * FROM Artist LIMIT 3")` |
| `db.get_usable_table_names()` | Liste les tables de la base. | `db.get_usable_table_names()` |
| `db.get_table_info([...])` | Décrit le schéma des tables demandées. | `db.get_table_info(["Artist"])` |
| `PyPDFLoader(chemin)` | Charge un PDF, une page par `Document`. | `PyPDFLoader("fichier.pdf").load()` |
| `Document` | Objet avec `page_content` (texte) et `metadata`. | `data[0].metadata` |
| `RecursiveCharacterTextSplitter` | Découpe des documents en chunks. | `RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)` |
| `HuggingFaceEmbeddings` | Calcule des embeddings avec un modèle local. | `HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")` |
| `embeddings.embed_query(texte)` | Renvoie l'embedding d'un texte. | `embeddings.embed_query("vacation")` |
| `InMemoryVectorStore(embeddings)` | Base de vecteurs en mémoire. | `InMemoryVectorStore(embeddings)` |
| `vector_store.add_documents(docs)` | Indexe des chunks. | `vector_store.add_documents(documents=all_splits)` |
| `vector_store.similarity_search(q, k)` | Renvoie les `k` chunks les plus proches de `q`. | `vector_store.similarity_search(question, k=3)` |
| `np.linalg.norm(v)` | Norme d'un vecteur. | `np.linalg.norm(a)` |
| `os.path.exists(chemin)` | Teste si un fichier existe. | `os.path.exists("Chinook.db")` |

---

