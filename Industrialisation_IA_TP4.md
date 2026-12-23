# TP4 — Le protocole MCP : connecter un agent à des serveurs d'outils, avec LangChain et Hugging Face

## Introduction générale

### Pourquoi ce TP ?

Dans le TP2, vous avez écrit des outils (tools) directement dans votre notebook. Cela marche pour un projet isolé, mais devient vite pénible : chaque application doit réécrire ses **connecteurs** vers les services qu'elle utilise.

Le **protocole MCP** (Model Context Protocol) règle ce problème. C'est un protocole ouvert qui standardise la façon dont un programme met des outils, des données et des consignes à disposition d'un modèle.

Ce TP vous fait :

- comprendre MCP et ce qu'est un serveur MCP ;
- utiliser un petit serveur MCP local (fourni) ;
- le brancher à un agent ;
- utiliser des serveurs MCP existants : un serveur d'heure et un serveur de recherche de vols.

Comme dans les TP précédents, les modèles sont des modèles open source de Hugging Face exécutés sur votre machine. Rappel du TP2 : avec un modèle local, l'appel d'outil automatique de `create_agent` ne fonctionne pas (`tool_calls` reste vide). Vous réutiliserez donc la boucle d'agent écrite à la main, en la rendant **asynchrone**.

### Qu'est-ce qu'un serveur MCP ?

Un **serveur MCP** est un programme qui publie des fonctionnalités que n'importe quelle application compatible peut utiliser. Un **client MCP** est l'application (ici votre notebook) qui s'y connecte.

Exemples de serveurs MCP :

- un serveur **GitHub** : lister les issues, créer une issue ;
- un serveur **agenda** : lire et ajouter des événements ;
- un serveur **base de données** : exécuter une requête SQL en lecture ;
- un serveur **heure** : donner l'heure dans un fuseau horaire (utilisé en Partie 5) ;
- un serveur **vols** : chercher des vols entre deux villes (utilisé en Partie 5) ;
- votre serveur **documentation** : chercher dans une mini-documentation (fourni en Partie 2).

### Client et serveur : qui est quoi ?

Dans le web classique, on pense « serveur = grosse machine dans le cloud » et « client = petite application ». Ici, ce n'est pas la taille ou la puissance qui compte. Les rôles se définissent par **qui initie les demandes** et **qui fournit le service**.

| Rôle | Ce qu'il fait | Dans ce TP |
|---|---|---|
| **Client** | **Initie** les demandes : « quels outils as-tu ? », « exécute cet outil avec ces arguments ». | Le notebook : l'application d'IA qui utilise le modèle |
| **Serveur** | **Attend** les demandes, exécute l'action (requête, calcul, lecture) et renvoie le résultat. | Le serveur de documentation, le serveur d'heure, le serveur de vols |

**Pourquoi le client est l'application d'IA, et le serveur est le service ?**

1. **Qui initie l'action ?** L'utilisateur parle à l'application d'IA (un assistant de bureau, un éditeur de code, votre notebook). Quand le modèle a besoin d'une information, c'est l'application qui envoie la demande. L'entité qui initie les demandes est toujours le client.
2. **Qui attend passivement ?** Une base de données, un système de fichiers ou une API ne prennent jamais l'initiative : ils attendent qu'on leur demande quelque chose, puis répondent. L'entité qui attend les demandes et renvoie les réponses est toujours le serveur.
3. **Qui contrôle ?** L'application choisit à quels serveurs elle se connecte et ce qu'elle accepte d'exécuter. Le serveur se contente d'exposer ce qu'il sait faire.





```
Utilisateur --- question ---> Application d'IA (client MCP + modèle)
                                      |
                           demande d'outil (initiée par le client)
                                      v
                              Serveur MCP (attend, exécute, répond)
                                      |
                              Base de données / API / fichiers
```

### Synchrone et asynchrone

Les outils MCP sont **asynchrones**. Voici la différence.

| | Synchrone | Asynchrone |
|---|---|---|
| Principe | Le programme exécute une instruction à la fois et **attend** la fin de chaque étape. | Le programme peut **mettre une fonction en pause** pendant une attente, et faire autre chose. |
| Pendant une attente (réponse d'un serveur, d'un fichier) | Tout est bloqué. | Les autres tâches continuent. |
| Écriture en Python | `def f():` et `f()` | `async def f():` et `await f()` |
| Exemple dans ce TP | `outil.invoke(...)` (TP2) | `await outil.ainvoke(...)` |

Retenez : un outil MCP s'exécute dans un autre programme (le serveur). Pour l'appeler, on envoie une demande puis on **attend** la réponse. C'est pourquoi on utilise `await`. La Partie 1 (Q1.4) détaille ce mécanisme.

### Objectifs

À la fin du TP, vous saurez :

1. Expliquer ce qu'est MCP, un serveur, un client et un canal de communication.
2. Distinguer les trois éléments qu'un serveur MCP peut publier : outils (tools), ressources et prompts.
3. Connecter un client `MultiServerMCPClient` et récupérer les outils, les ressources et le prompt d'un serveur.
4. Utiliser des outils MCP dans une boucle d'agent asynchrone, avec un modèle local.
5. Connecter des serveurs MCP existants (local ou distant) et en inspecter les outils.
6. Évaluer les limites d'un petit modèle face à des outils MCP réels.

### Organisation du TP

| Partie | Thème |
|---|---|
| 0 | Préparation de l'environnement, du token et du modèle |
| 1 | Comprendre MCP et l'asynchrone |
| 2 | Le serveur MCP local (fourni) |
| 3 | Se connecter avec un client MCP |
| 4 | Un agent avec des outils MCP |
| 5 | Serveurs MCP existants : l'heure et les vols |
| 6 | Bilan |



### Vocabulaire commun

| Terme | Définition simple |
|---|---|
| MCP (Model Context Protocol) | Protocole ouvert qui standardise la façon de mettre des outils, des ressources et des prompts à disposition d'un modèle. |
| Serveur MCP | Programme placé devant un service (base de données, API, fichiers). Il **attend** les demandes et publie des outils, des ressources et des prompts. |
| Client MCP | Programme (ici le notebook, qui utilise le modèle) qui **initie** les demandes vers un ou plusieurs serveurs MCP. |
| Connecteur | Code qui relie une application à un service (GitHub, agenda, base de données...). |
| Outil (tool) | Fonction que le modèle peut demander d'exécuter. C'est la même notion qu'au TP2. |
| Ressource (resource) | Donnée en lecture seule publiée par le serveur, avec une adresse, comme `docs://overview`. |
| Prompt | Consigne publiée par le serveur, que le client peut récupérer. |
| Transport | Canal de communication utilisé pour acheminer les messages entre le client MCP et le serveur MCP. |
| Coroutine | Fonction asynchrone (`async def`), qui peut se mettre en pause pendant une attente. |

### Schéma d'ensemble

```
serveur MCP (outils, ressources, prompts)
---
transport : canal de communication (stdio ou streamable_http)
---
client MCP (MultiServerMCPClient) : découvre les outils
---
agent : modèle + system prompt + outils MCP
---
réponse
```

### Modèles utilisés

- Modèle principal : `Qwen/Qwen2.5-0.5B-Instruct` (le plus léger). Test facultatif si votre PC le permet : `Qwen/Qwen2.5-1.5B-Instruct`, plus fiable pour produire le format d'appel d'outil.

Vérifiez sur le Hub que ces noms existent encore avant le TP.

---

## Partie 0 — Préparation

Cette partie réutilise la mise en place des TP précédents et ajoute les bibliothèques MCP.

**Bibliothèques :**

- `mcp` : bibliothèque officielle Python du protocole. Elle contient `FastMCP`, utilisé par le serveur fourni.
- `langchain-mcp-adapters` : transforme les outils d'un serveur MCP en outils LangChain. Elle fournit `MultiServerMCPClient`.
- `mcp-server-time` : serveur MCP existant, qui donne l'heure dans un fuseau horaire (Partie 5).

### C'est quoi `langchain-mcp-adapters` ?

`langchain-mcp-adapters` est une petite bibliothèque Python qui fait le lien entre **MCP** et **LangChain**. Un « adaptateur » (adapter) convertit un format en un autre.

- Elle se connecte à un ou plusieurs serveurs MCP, grâce à la classe `MultiServerMCPClient`.
- Elle récupère les outils publiés par ces serveurs et les **convertit en outils LangChain** (`StructuredTool`), donc utilisables comme les outils du TP2.
- Elle permet aussi de récupérer les ressources et les prompts d'un serveur.

Sans elle, il faudrait écrire soi-même le code qui dialogue avec le serveur MCP et traduit ses outils dans le format de LangChain. Ne la confondez pas avec la bibliothèque `mcp`, qui sert surtout à **écrire** un serveur MCP (`FastMCP`).

**Démarche.** Installer les paquets, écrire le token dans la première cellule du notebook, appliquer le correctif pour Windows si besoin, charger le modèle.

### Q0.1 — Installer les bibliothèques

```
pip install langchain langchain-huggingface langgraph transformers torch accelerate mcp langchain-mcp-adapters mcp-server-time
```

Indication : utilisez le même environnement virtuel que pour les TP précédents.

Résultat attendu : `pip list` affiche `mcp`, `langchain-mcp-adapters` et `mcp-server-time`.

### Q0.2 — Renseigner le token

Écrivez votre token Hugging Face directement dans la première cellule du notebook. Attention : ce token est personnel, ne partagez jamais un notebook qui le contient.

```python
import os

HF_TOKEN = "hf_xxxxxxxxxxxxxxxx"      # TODO : votre token Hugging Face
os.environ["HF_TOKEN"] = HF_TOKEN     # les bibliothèques HF lisent cette variable
```

Indication : c'est le même token que dans les TP précédents.

Résultat attendu : la cellule s'exécute sans erreur et n'affiche rien.

### Q0.3 — Correctif pour Windows

Un serveur MCP local est lancé comme **sous-processus** du notebook (un programme démarré par un autre programme). Sous Windows, Jupyter a besoin de deux réglages pour que cela fonctionne : une boucle d'événements qui gère les sous-processus, et un flux d'erreurs standard valide. Exécutez la cellule suivante. Sous Linux ou macOS, elle ne fait rien.

```python
import sys
import asyncio

if sys.platform == "win32":
    # 1. Boucle d'événements qui gère les sous-processus
    if not isinstance(asyncio.get_event_loop_policy(), asyncio.WindowsProactorEventLoopPolicy):
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

    # 2. Flux d'erreurs valide pour lancer les serveurs MCP
    if "ipykernel" in sys.modules:
        sys.stderr = sys.__stderr__
```

Indication : la boucle d'événements est le mécanisme qui exécute les coroutines et les met en pause pendant les attentes.

Résultat attendu : la cellule s'exécute sans erreur.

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
        "do_sample": False,       # réponses reproductibles, utile pour les outils
    },
)
model = ...                       # TODO : ChatHuggingFace(llm=llm)
```

Indication : `ChatHuggingFace` reçoit le pipeline dans son argument `llm`.

Résultat attendu : pas d'erreur. `type(model)` affiche `ChatHuggingFace`.

---

## Partie 1 — Comprendre MCP et l'asynchrone

**Objectif.** Comprendre à quoi sert MCP, ce qu'un serveur peut publier, comment client et serveur communiquent, et pourquoi le code client est asynchrone.

### Avant MCP : un connecteur par couple application / service

Sans standard, chaque application écrit son propre **connecteur** pour chaque **service** qu'elle veut utiliser.

- **Services** : Google Agenda, GitHub, Slack, une base de données SQL.
- **Applications** : un chatbot d'entreprise, un assistant de code dans un éditeur, une application de bureau.

Avec 3 applications et 4 services, il faut écrire **3 × 4 = 12 connecteurs**, et les réécrire quand un service change.

### Avec MCP : un serveur par service, un client par application

- Chaque service est publié **une seule fois**, par un serveur MCP (un serveur Agenda, un serveur GitHub, un serveur Slack, un serveur SQL).
- Chaque application embarque **un seul** client MCP.
- Tous les clients parlent à tous les serveurs de la même façon.

Avec 3 applications et 4 services : **3 clients + 4 serveurs = 7 éléments** au lieu de 12.

### Outil MCP et outil du TP2 : quelle différence ?

Un outil (tool) est une fonction que le modèle peut demander d'exécuter. La notion est la même au TP2 et ici. Ce qui change, c'est **où** l'outil est écrit et **qui** l'exécute.

| | Outil du TP2 (`@tool`) | Outil MCP |
|---|---|---|
| Où est écrit le code ? | Dans votre notebook | Dans le serveur MCP |
| Qui l'exécute ? | Le notebook | Le serveur, dans un autre programme |
| Comment l'appeler ? | `outil.invoke(...)` (synchrone) | `await outil.ainvoke(...)` (asynchrone) |
| Réutilisation | Il faut copier le code dans chaque projet | Il suffit de se connecter au même serveur |
| Côté LangChain | Objet `StructuredTool` | Même objet `StructuredTool` : l'agent ne fait pas la différence |

Exemple : l'outil `square_root` du TP2 est dans votre notebook. Un outil `get_current_time` du serveur d'heure est dans le serveur d'heure. Dans les deux cas, le modèle voit un nom, une description et des arguments.

### Q1.1 — Vérifier la différence

Répondez à ces trois questions, avec vos mots.

1. Où s'exécute le code d'un outil MCP : dans le notebook ou dans le serveur ?
2. Quelle méthode faut-il utiliser pour appeler un outil MCP : `invoke` ou `ainvoke` ?
3. Quel avantage y a-t-il à utiliser un serveur MCP existant plutôt qu'à réécrire l'outil dans le notebook ?

Indication : reprenez le tableau ci-dessus.

Résultat attendu : (1) dans le serveur ; (2) `ainvoke`, avec `await` ; (3) on évite d'écrire et de maintenir l'outil, et le même serveur sert plusieurs applications.

### Les trois éléments qu'un serveur MCP peut publier

| Élément | Qui l'utilise ? | À quoi sert-il ? | Exemple |
|---|---|---|---|
| Outil (tool) | Le **modèle**, qui décide de l'appeler | Faire une action ou un calcul | `search_docs(query)` : chercher dans la documentation ; `get_current_time(timezone)` : donner l'heure |
| Ressource (resource) | L'**application**, qui choisit de la lire | Fournir une donnée en lecture seule, avec une adresse | `docs://overview` : la liste des sujets de la documentation |
| Prompt | L'**application**, qui le récupère | Fournir une consigne prête à l'emploi (system prompt) | « You are a documentation assistant. Use search_docs... » |

Règle simple : si le modèle doit pouvoir déclencher l'action lui-même, c'est un **outil**. Si l'application veut simplement lire un contenu, c'est une **ressource**. Si c'est une consigne de rôle, c'est un **prompt**.

### Q1.2 — Classer des éléments

Pour chaque élément ci-dessous, dites s'il doit être publié comme outil, ressource ou prompt, et expliquez pourquoi en une phrase.

1. Une fonction qui réserve une salle de réunion.
2. Le règlement intérieur, en lecture seule.
3. Une consigne « Tu es un assistant RH, réponds poliment ».
4. Une fonction qui convertit des euros en dirhams.

Indication : posez-vous la question « est-ce que le modèle doit pouvoir le déclencher ? ».

Résultat attendu : 1 outil (action) ; 2 ressource (donnée en lecture seule) ; 3 prompt (consigne de rôle) ; 4 outil (calcul que le modèle appelle).

### Le transport : le canal de communication entre client et serveur

Le **transport** est le **canal de communication utilisé pour acheminer les messages entre le client MCP et le serveur MCP**. Ce TP en utilise deux.

| Transport | Où tourne le serveur ? | Ce que le client fournit | Exemple dans ce TP |
|---|---|---|---|
| `stdio` | Sur votre machine. Le client le **lance** lui-même comme sous-processus et lui parle par son entrée et sa sortie standard. | Une commande (`command`) et ses arguments (`args`) | Le serveur de documentation, le serveur d'heure |
| `streamable_http` | Ailleurs, sur Internet ou sur un réseau. Il tourne déjà. | Une adresse web (`url`) | Le serveur de vols de Kiwi.com |

### Q1.3 — Choisir le transport

Pour chaque cas, dites quel transport convient (`stdio` ou `streamable_http`) et ce que vous devez écrire dans la configuration du client.

1. Un serveur que vous avez écrit dans le fichier `mon_serveur.py`, sur votre machine.
2. Un serveur de météo hébergé par une entreprise à l'adresse `https://exemple.com/mcp`.

Indication : l'un se lance avec une commande, l'autre se joint avec une adresse.

Résultat attendu : 1 `stdio`, avec `command` (l'interpréteur Python) et `args` (`["mon_serveur.py"]`) ; 2 `streamable_http`, avec `url`.

### Les coroutines

Une **coroutine** est une fonction capable de suspendre son exécution (mise en pause) à un moment précis pour laisser d'autres tâches s'exécuter, puis de reprendre exactement là où elle s'était arrêtée. C'est la brique de base de la programmation asynchrone, très utilisée en Python avec `async def` et `await`, notamment pour développer des serveurs et des clients MCP.

- **Fonction classique (synchrone)** : elle s'exécute du début à la fin sans s'arrêter. Si elle attend une réponse d'un serveur MCP ou d'une API, tout le programme est bloqué pendant l'attente.
- **Coroutine (asynchrone)** : face à une opération longue (requête réseau, lecture de fichier), elle utilise le mot-clé `await` pour dire « je mets mon exécution en pause en attendant la réponse, le processeur peut faire autre chose ». Dès que la donnée arrive, elle reprend son fil.

### Q1.4 — Observer une coroutine

Exécutez les trois cellules suivantes, l'une après l'autre. Que renvoie chacune ?

Cellule 1 : définition de la coroutine.

```python
async def add_later(a, b):
    await asyncio.sleep(1)          # attente simulée (réseau, processus...)
    return a + b
```

Explication : `add_later` n'est pas une fonction classique, c'est une coroutine (`async def`). L'instruction `await asyncio.sleep(1)` simule une opération lente, comme un appel réseau vers un serveur MCP. Pendant cette attente, Python met la fonction en pause sans bloquer le reste du programme.

Cellule 2 : appel sans `await`.

```python
result = add_later(2, 3)
print(type(result))
```

Explication : sans `await`, le code à l'intérieur de la fonction ne s'exécute pas. Python crée simplement un objet prêt à être lancé (une promesse d'exécution). `print(type(result))` affiche donc `<class 'coroutine'>` et non le résultat du calcul.

Cellule 3 : appel avec `await`.

```python
result = await add_later(2, 3)      # dans une cellule Jupyter
print(result)
```

Explication : le mot-clé `await` demande à la boucle d'événements (event loop) de lancer la coroutine et d'attendre sa fin. Après 1 seconde, la fonction renvoie 5 et `print(result)` affiche bien `5`.

Question : pourquoi les outils MCP sont-ils asynchrones ?

Indication : un outil MCP envoie une demande à un autre programme, puis attend la réponse.

Résultat attendu : la deuxième cellule affiche `<class 'coroutine'>`. La troisième affiche `5` après une seconde. Les outils MCP sont asynchrones parce qu'ils attendent la réponse d'un serveur.

---

## Partie 2 — Le serveur MCP local (fourni)

Cette partie ne contient pas d'exercice. Le serveur est **fourni** : vous le sauvegardez dans un fichier `mcp_server.py` à côté de votre notebook, puis vous lisez les explications pour comprendre ce qu'il publie. Vous n'avez pas besoin de comprendre chaque ligne.

### Le fichier `mcp_server.py`

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("local_server")

DOCS = {
    "mcp": "MCP (Model Context Protocol) is an open protocol that standardises how applications give tools, resources and prompts to language models.",
    "langchain-mcp-adapters": "langchain-mcp-adapters is a lightweight wrapper that makes MCP tools compatible with LangChain and LangGraph. Its MultiServerMCPClient connects to one or several MCP servers and returns their tools as LangChain tools.",
    "stdio": "With the stdio transport, the client starts the MCP server as a subprocess and exchanges messages through its standard input and output.",
    "streamable_http": "With the streamable HTTP transport, the MCP server runs at a URL and the client sends it HTTP requests.",
}

@mcp.tool()
def search_docs(query: str) -> str:
    """Search the documentation about MCP and return the matching entries."""
    words = query.lower().split()
    found = []
    for key, text in DOCS.items():
        if any(w in key.lower() or w in text.lower() for w in words):
            found.append(f"{key}: {text}")
    return "\n".join(found) or "No result."

@mcp.resource("docs://overview")
def overview() -> str:
    """List of the topics available in the documentation."""
    return "Topics: " + ", ".join(DOCS.keys())

@mcp.prompt()
def prompt() -> str:
    """System prompt for a documentation assistant."""
    return (
        "You are a documentation assistant. "
        "Use the search_docs tool to answer questions about MCP. "
        "Answer in two or three sentences."
    )

if __name__ == "__main__":
    mcp.run(transport="stdio")
```

### Explications globales

- **`FastMCP("local_server")`** : crée le serveur et lui donne un nom. `FastMCP` vient de la bibliothèque Python `mcp`.
- **`DOCS`** : une mini-documentation de quatre entrées. C'est la donnée sur laquelle le serveur travaille.
- **`@mcp.tool()`** : ce décorateur (issu de la bibliothèque `FastMCP` / `mcp`) permet de transformer une simple fonction Python en outil (tool) exécutable par un modèle de langage (LLM) via le protocole MCP. Le nom de la fonction, sa docstring et ses annotations de type deviennent le nom, la description et les arguments vus par le modèle, comme avec `@tool` au TP2. Ici, `search_docs` cherche un mot dans `DOCS`.
- **`@mcp.resource("docs://overview")`** : publie la valeur renvoyée par la fonction comme ressource, accessible par son adresse. Ici, la liste des sujets.
- **`@mcp.prompt()`** : publie une consigne. Le nom de la fonction (`prompt`) est le nom du prompt côté client.
- **`mcp.run(transport="stdio")`** : démarre le serveur avec le transport `stdio`.

### Tester le serveur à la main

Vous pouvez lancer le fichier dans un terminal avec `python mcp_server.py`. Il ne rend pas la main et n'affiche rien : un serveur `stdio` attend les messages d'un client. Arrêtez-le avec Ctrl+C. En pratique, vous n'avez pas à le lancer : c'est le client MCP du notebook qui le démarre (Partie 3).

---

## Partie 3 — Se connecter avec un client MCP

**Objectif.** Connecter le notebook au serveur de la Partie 2, et récupérer ses outils, ses ressources et son prompt.

**Notions utilisées :**

- **`MultiServerMCPClient`** : client de `langchain-mcp-adapters` qui peut se connecter à un ou plusieurs serveurs. On lui donne un dictionnaire : une clé par serveur (le nom que vous choisissez) et, pour chacun, sa configuration.
- **Configuration `stdio`** : `{"transport": "stdio", "command": ..., "args": [...]}`. Le client exécute la commande avec les arguments pour lancer le serveur.
- **Configuration `streamable_http`** : `{"transport": "streamable_http", "url": ...}`.
- **`sys.executable`** : chemin de l'interpréteur Python en cours d'utilisation. Utiliser ce chemin comme commande évite de lancer un autre Python que celui de votre environnement virtuel.
- **Outil LangChain** : objet `StructuredTool`, avec `name`, `description` et `args`, comme au TP2. Les outils MCP sont convertis dans ce format.
- **Blob** : objet qui contient le contenu d'une ressource (voir l'encadré ci-dessous).
- **`dir(objet)`** : fonction Python qui renvoie la liste des attributs et des méthodes disponibles pour cet objet. Par exemple, `dir(resources[0])` liste ce que l'on peut faire avec le premier élément de la liste `resources`.



**Démarche.**

1. Décrire le serveur dans la configuration du client.
2. Récupérer et inspecter les outils.
3. Lire la ressource et le prompt.
4. Appeler un outil de façon asynchrone (`ainvoke`), puis de façon synchrone (`invoke`).

### Q3.1 — Créer le client

Créez le client pour votre serveur local, sous le nom `"local_server"`.

```python
from langchain_mcp_adapters.client import MultiServerMCPClient

client = MultiServerMCPClient(
    {
        "local_server": {
            "transport": "stdio",
            "command": sys.executable,        # l'interpréteur Python courant
            "args": [...],                    # TODO : une liste contenant le chemin du fichier du serveur
        }
    }
)
```

Indication : `args` est une liste de chaînes de caractères, par exemple `["mcp_server.py"]`. Le chemin est relatif au dossier du notebook.

Résultat attendu : pas d'erreur. À ce stade, le serveur n'est pas encore lancé : le client le lancera à la première demande.

### Q3.2 — Récupérer les outils

Récupérez les outils du serveur, puis affichez pour chacun son type, son nom, sa description et ses arguments.

```python
tools = await client.get_tools()

for t in tools:
    # TODO : afficher type(t).__name__, t.name, t.description et t.args
    ...
```

Indication : `get_tools()` est une coroutine : il faut écrire `await` devant. Les attributs sont les mêmes qu'au TP2.

Résultat attendu : un seul outil, `search_docs`, de type `StructuredTool`, avec sa description et un argument `query` de type chaîne de caractères. Ce sont les informations écrites dans le serveur.

### Q3.3 — Lire la ressource

Récupérez les ressources du serveur et affichez le contenu de la première.

```python
resources = await client.get_resources("local_server")
print(type(resources), len(resources))
print(type(resources[0]))
print(dir(resources[0]))
# TODO : afficher le contenu de resources[0] sous forme de texte
```

Indication : `resources[0]` est un `Blob`. `dir(resources[0])` liste ses attributs et méthodes : cherchez celle qui renvoie le contenu en texte (son nom commence par `as_`).

Résultat attendu : une liste d'un élément, de type `Blob`. Son contenu en texte est la liste des sujets du serveur.

### Q3.4 — Récupérer le prompt

Récupérez le prompt `"prompt"` du serveur. Affichez d'abord le contenu du premier message, puis stockez ce texte dans la variable `prompt`.

```python
messages = await client.get_prompt("local_server", "prompt")
print(type(messages), len(messages))

# TODO : afficher le contenu du premier message
...

prompt = ...      # TODO : le contenu du premier message
```

Indication : `get_prompt(nom_du_serveur, nom_du_prompt)` renvoie une liste de messages. Le texte est dans l'attribut `content` du premier message : `messages[0].content`.

Résultat attendu : le texte du prompt défini dans le serveur s'affiche, et la variable `prompt` contient ce même texte.

### Q3.5 — Appeler l'outil avec `ainvoke`

Appelez l'outil `search_docs` sans modèle, de façon asynchrone, avec la requête `"langchain-mcp-adapters"`, puis affichez le résultat.

```python
search = tools[0]                  # l'outil search_docs

result = ...       # TODO : appliquer ainvoke sur search, avec await, et l'argument {"query": "langchain-mcp-adapters"}
# TODO : afficher le résultat avec un libellé, par exemple : Async result: ...
...
```

Indication : `ainvoke` s'applique sur la variable `search`, comme `invoke` au TP2 : `await search.ainvoke(...)`. L'argument est un dictionnaire dont la clé est le nom de l'argument de l'outil. Pour l'affichage, `print("Async result:", result)`.

Résultat attendu : `Async result:` suivi du texte de l'entrée `langchain-mcp-adapters`.

### Q3.6 — Appeler l'outil avec `invoke`

Appelez maintenant le même outil de façon synchrone, avec `.invoke(...)`. Décrivez ce qui se passe.

```python
result_sync = search.invoke({"query": "langchain-mcp-adapters"})
print("Sync result:", result_sync)
```

Question : pourquoi ce résultat est-il différent de celui de la Q3.5 ?

Indication : un outil MCP s'exécute dans un autre programme, et attend donc une réponse. Relisez le tableau « synchrone et asynchrone » de l'introduction.

Résultat attendu : l'appel peut échouer avec un message qui indique que l'outil ne supporte que l'appel asynchrone. C'est normal pour un outil MCP : il faut utiliser `await outil.ainvoke(...)`.

---

## Partie 4 — Un agent avec des outils MCP

**Objectif.** Utiliser les outils MCP avec votre modèle local, d'abord avec `create_agent` (qui échoue, comme au TP2), puis avec la boucle d'agent écrite à la main, rendue asynchrone.

**Notions utilisées :**

- **`create_agent(..., tools=tools)`** : donne la liste d'outils à l'agent. Avec MCP, la liste vient directement de `get_tools()` : on n'écrit aucun outil dans le notebook.
- **`agent.ainvoke(...)`** : version asynchrone de `agent.invoke(...)`.
- **Découverte dynamique** : le notebook ne connaît pas les outils à l'avance. Il les découvre en se connectant. Si le serveur ajoute un outil, le notebook le voit sans changer de code.
- **Boucle d'agent asynchrone** : même boucle qu'au TP2, mais avec `async def` et `await` pour exécuter les outils.

**Démarche.**

1. Essayer l'agent LangChain avec les outils MCP.
2. Constater que le modèle n'appelle pas l'outil.
3. Écrire la boucle manuelle asynchrone.
4. Tester avec et sans outil, et comparer.

### Q4.1 — Essayer l'agent LangChain

Créez l'agent avec le modèle, les outils MCP et le prompt du serveur, puis posez la question « Tell me about the langchain-mcp-adapters library ».

```python
from langchain.agents import create_agent
from langchain.messages import HumanMessage
from pprint import pprint

agent = create_agent(
    model=...,                  # TODO : la variable model
    tools=...,                  # TODO : la variable tools
    system_prompt=...,          # TODO : la variable prompt
)

response = await agent.ainvoke(
    {"messages": [HumanMessage(content="Tell me about the langchain-mcp-adapters library")]}
)
print(response["messages"][-1].content)
pprint(response["messages"])
print(response["messages"][-1].tool_calls)
```

Indication : écrivez directement les noms des variables, sans parenthèses et sans guillemets : `model`, `tools`, `prompt`.

Résultat attendu : une réponse inventée à partir des connaissances du modèle, 2 messages seulement, et `tool_calls` vide. C'est la même limite qu'au TP2 : avec un pipeline local, les outils ne sont pas transmis au modèle.

### Q4.2 — Expliquer le résultat

Pourquoi l'outil n'a-t-il pas été appelé, alors que MCP a bien fourni les outils à l'agent ? MCP règle-t-il ce problème ?

Indication : MCP standardise la façon de publier les outils. Il ne change rien à la façon dont le modèle décide de les appeler.

Résultat attendu : le problème vient du lien entre LangChain et le pipeline local (les outils ne sont pas transmis au modèle et `tool_calls` n'est pas lu). MCP fournit les outils, mais ne rend pas un petit modèle capable de les utiliser.

### Q4.3 — Préparer la boucle manuelle

Construisez un dictionnaire des outils (nom vers outil), puis le texte qui les décrit au modèle. Cette fois, tout est généré à partir de ce que le serveur publie.

```python
import json
import re
from langchain.messages import SystemMessage, AIMessage

TOOLS = {...}      # TODO : {t.name: t for t in tools}

tools_description = "\n".join(
    f"- {t.name}: {t.description} Arguments: {t.args}" for t in TOOLS.values()
)

system_prompt = f"""
{prompt}

You can use tools. Available tools:
{tools_description}

If you need a tool, answer ONLY with one JSON object on one line, like:
{{"tool": "<tool name>", "args": {{...}}}}
If you do not need a tool, answer normally in plain text.

Example:
User: What is MCP?
Assistant: {{"tool": "search_docs", "args": {{"query": "mcp"}}}}
"""
print(system_prompt)
```

Indication : `{t.name: t for t in tools}` est une compréhension de dictionnaire : une entrée par outil.

Résultat attendu : le prompt contient le texte du serveur, la description générée de `search_docs`, la règle de format et un exemple.

### Q4.4 — Les fonctions d'analyse et d'exécution

Recopiez `parse_tool_call` du TP2. Réécrivez `run_tool` en version asynchrone : elle attend l'exécution de l'outil avec `await`.

```python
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

async def run_tool(call):
    """
    Exécute l'outil MCP demandé par le modèle.

    Args:
        call: dict {"tool": str, "args": dict}

    Returns:
        str, résultat de l'outil (1000 caractères au plus) ou message d'erreur
    """
    name = call["tool"]
    if name not in TOOLS:
        return f"Error: unknown tool '{name}'"
    try:
        result = ...        # TODO : await TOOLS[name].ainvoke(call["args"])
        return str(result)[:1000]
    except Exception as e:
        return f"Error: {e}"
```

Question : pourquoi limite-t-on le résultat à 1000 caractères ?

Indication : revoyez la fenêtre de contexte : un petit modèle supporte mal les longs textes.

Résultat attendu : `await run_tool({"tool": "search_docs", "args": {"query": "stdio"}})` renvoie le texte de l'entrée `stdio`.

### Q4.5 — La boucle d'agent asynchrone

Écrivez `run_agent(question, max_steps=3)` en version asynchrone.

```python
async def run_agent(question, max_steps=3):
    """
    Boucle d'agent asynchrone, avec des outils MCP.

    Args:
        question: str, question de l'utilisateur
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
        result = ...         # TODO : await run_tool(call)
        print(f"[tour {step}] outil {call['tool']} : {result}")
        # TODO : ajouter à messages un AIMessage(text), puis un HumanMessage qui contient
        #        le résultat de l'outil et demande de répondre à la question avec ce résultat
        ...
    return "Stopped: max_steps reached"
```

Indication : `run_tool` est une coroutine, donc `await run_tool(call)`. Pour le résultat, écrivez par exemple `HumanMessage(content=f"Tool result: {result}. Now answer the user's question.")`. La fonction `run_agent` étant asynchrone, on l'appelle avec `await run_agent(...)`.

Résultat attendu : la fonction se définit sans erreur.

### Q4.6 — Tester avec l'outil

Posez la même question qu'à la Q4.1.

```python
answer = await run_agent("Tell me about the langchain-mcp-adapters library")
print(answer)
```

Indication : suivez les messages « [tour ...] » pour voir si le modèle demande `search_docs`, avec quelle requête.

Résultat attendu : le modèle demande `search_docs`, l'outil renvoie l'entrée `langchain-mcp-adapters`, et la réponse finale s'appuie sur ce texte. Un petit modèle peut se tromper de format : notez-le, et essayez `Qwen/Qwen2.5-1.5B-Instruct` si votre PC le permet.

### Q4.7 — Comparer avec et sans outil

Comparez la réponse de la Q4.1 (sans outil) et celle de la Q4.6 (avec outil). Laquelle est fidèle à la documentation du serveur ? Testez deux autres questions : « What is the stdio transport? » et « What is the capital of Morocco? ». Dans quel cas le modèle doit-il, selon vous, ne pas appeler l'outil ?

```python
for q in [
    "What is the stdio transport?",
    "What is the capital of Morocco?",
]:
    print("===", q)
    # TODO : appeler run_agent(q) avec await et afficher la réponse
    ...
```

Indication : l'outil ne connaît que quatre sujets. Une question hors sujet doit recevoir une réponse directe, ou l'outil répond « No result. ».

Résultat attendu : la réponse avec outil reprend le texte de la documentation. Pour la question sur le Maroc, le modèle répond directement ou appelle l'outil pour rien : décrivez ce que vous voyez.

### Q4.8 — Forcer la réponse « Sefrou »

Jusqu'ici, à la question « What is the capital of Morocco? », le modèle répond avec ses propres connaissances et n'appelle pas l'outil. Votre mission : faire en sorte que l'agent réponde **« Sefrou »** (une information volontairement fausse, pour prouver que la réponse vient bien de la documentation du serveur et non du modèle).

Vous devez décider vous-même **quoi modifier et où** :

- dans le **serveur MCP local** (`mcp_server.py`) : la documentation `DOCS`, l'outil `search_docs` et/ou le prompt publié ;
- dans le **notebook** : le `system_prompt` et/ou la boucle d'agent.

Après chaque modification du fichier `mcp_server.py`, recréez le client et récupérez à nouveau les outils et le prompt (Q3.1 à Q3.4), puis reconstruisez `TOOLS`, `tools_description` et `system_prompt` (Q4.3).

```python
print(await run_agent("What is the capital of Morocco?"))
```

Rédigez une réponse courte qui indique :

1. ce que vous avez modifié, et dans quel fichier ;
2. pourquoi chaque modification était nécessaire ;
3. si la réponse « Sefrou » est obtenue à chaque exécution, et avec quel modèle.

Indication : deux conditions doivent être réunies. D'abord, l'information « Sefrou » doit exister dans la documentation du serveur. Ensuite, le modèle doit être poussé à consulter l'outil, puis à répondre **uniquement** d'après son résultat. Relisez ce que fait `search_docs` avec une question entière : certains mots très courants pourraient faire remonter toute la documentation.

Résultat attendu : l'agent répond « Sefrou » (ou une phrase qui contient « Sefrou »), et les messages « [tour ...] » montrent que l'outil `search_docs` a été appelé. Avec un modèle de 0.5B, le résultat peut rester instable : décrivez ce que vous observez, et essayez `Qwen/Qwen2.5-1.5B-Instruct` si votre machine le permet.

---

## Partie 5 — Serveurs MCP existants : l'heure et les vols

**Objectif.** Utiliser des serveurs MCP écrits par d'autres, sans écrire de code serveur, et mesurer la difficulté pour un petit modèle.

**Notions utilisées :**

- **Serveur d'heure (`mcp_server_time`)** : serveur MCP existant qui donne l'heure courante dans un fuseau horaire. On le lance avec la commande `python -m mcp_server_time`.
- **Fuseau horaire** : identifiant de région, comme `Africa/Casablanca`. L'option `--local-timezone=...` fixe le fuseau par défaut.
- **Serveur distant** : serveur hébergé sur Internet, joint avec une adresse (transport `streamable_http`). Ici, un serveur de recherche de vols de Kiwi.com.
- **Schéma d'arguments complexe** : un outil qui demande plusieurs arguments dans un format précis (codes d'aéroports, dates). C'est plus difficile à remplir pour un petit modèle.

**Démarche.**

1. Brancher le serveur d'heure et l'utiliser avec la boucle de la Partie 4.
2. Brancher le serveur de vols et inspecter ses outils.
3. Tester une demande de vol, et analyser le résultat.

### Q5.1 — Brancher le serveur d'heure

Créez un client pour le serveur d'heure, avec le fuseau `Africa/Casablanca`, et listez ses outils.

```python
client = MultiServerMCPClient(
    {
        "time": {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "mcp_server_time", "--local-timezone=Africa/Casablanca"],
        }
    }
)

tools = await client.get_tools()
for t in tools:
    # TODO : afficher t.name, t.description et t.args
    ...
```

Indication : vous n'écrivez aucun code serveur : `mcp_server_time` est un module Python installé à la Q0.1. Il est lancé par le client, comme votre serveur local.

Résultat attendu : un ou deux outils (par exemple un outil qui donne l'heure courante dans un fuseau, et un outil de conversion d'heure), avec leurs arguments.

### Q5.2 — Poser la question de l'heure

Reconstruisez `TOOLS`, `tools_description` et `system_prompt` pour ces nouveaux outils (sans le prompt du serveur local), puis posez la question « What time is it in Casablanca? ».

```python
TOOLS = {...}                    # TODO : {t.name: t for t in tools}
tools_description = ...          # TODO : même code qu'à la Q4.3

system_prompt = f"""
You can use tools. Available tools:
{tools_description}

If you need a tool, answer ONLY with one JSON object on one line, like:
{{"tool": "<tool name>", "args": {{...}}}}
If you do not need a tool, answer normally in plain text.
"""

answer = await run_agent("What time is it in Casablanca?")
print(answer)
```

Indication : l'outil d'heure attend un nom de fuseau horaire en argument : le modèle doit donc écrire `Africa/Casablanca` dans sa demande. Si votre petit modèle n'y arrive pas, ajoutez un exemple dans le prompt, avec le nom exact de l'outil que vous avez vu à la Q5.1.

Résultat attendu : le modèle demande l'outil d'heure avec le bon fuseau, l'outil renvoie l'heure, et la réponse finale la reprend.

### Q5.3 — Pourquoi un modèle seul ne peut pas répondre

Un modèle de langage sans outil peut-il connaître l'heure actuelle ? Pourquoi ? Que gagne-t-on à brancher un serveur MCP existant plutôt qu'à écrire cet outil soi-même ?

Indication : revoyez les connaissances figées (TP2, Partie 1) et le calcul « connecteurs » de la Partie 1.

Résultat attendu : non, le modèle ne connaît pas l'heure actuelle (connaissances figées, pas d'horloge). Brancher un serveur existant évite d'écrire, de tester et de maintenir l'outil, et le même serveur sert plusieurs applications.

### Q5.4 — Brancher un serveur distant de vols

Créez un client pour le serveur de recherche de vols de Kiwi.com, hébergé sur Internet, et listez ses outils. Ce serveur peut être indisponible : dans ce cas, notez le message d'erreur et passez à la Q5.7.

```python
client = MultiServerMCPClient(
    {
        "travel_server": {
            "transport": "streamable_http",
            "url": "https://mcp.kiwi.com",
        }
    }
)

tools = await client.get_tools()
print(len(tools))
for t in tools:
    # TODO : afficher t.name et t.description
    ...
```

Indication : `streamable_http` demande une adresse (`url`) et non une commande. Aucun fichier ni sous-processus local n'est lancé.

Résultat attendu : une liste d'outils de recherche de vols, avec leurs descriptions.

### Q5.5 — Lire le schéma de l'outil de recherche

Choisissez l'outil qui recherche des vols et affichez ses arguments. Combien d'arguments y a-t-il ? Lesquels sont obligatoires ? Quels formats (codes de villes, dates) sont attendus ?

```python
flight_tool = tools[0]            # TODO : choisir l'outil de recherche de vols d'après son nom
pprint(flight_tool.args)
```

Indication : `flight_tool.args` est un dictionnaire : une clé par argument, avec son type et parfois une description. Le schéma complet est dans `flight_tool.args_schema`.

Résultat attendu : plusieurs arguments (lieux de départ et d'arrivée, date de départ, etc.), avec des formats précis.

### Q5.6 — Demander un vol à l'agent

Reconstruisez `TOOLS`, `tools_description` et `system_prompt` pour les outils de vols, avec la consigne « You are a travel agent. No follow up questions. ». Posez la question « Get me a direct flight from San Francisco to Tokyo on March 31st ».

```python
TOOLS = {...}                    # TODO : {t.name: t for t in tools}
tools_description = ...          # TODO : même code qu'à la Q4.3

system_prompt = f"""
You are a travel agent. No follow up questions.

You can use tools. Available tools:
{tools_description}

If you need a tool, answer ONLY with one JSON object on one line, like:
{{"tool": "<tool name>", "args": {{...}}}}
If you do not need a tool, answer normally in plain text.
"""

answer = await run_agent("Get me a direct flight from San Francisco to Tokyo on March 31st", max_steps=3)
print(answer)
```

Indication : suivez les tours pour voir le JSON écrit par le modèle. Les descriptions de plusieurs outils peuvent remplir la fenêtre de contexte d'un petit modèle.

Résultat attendu : très probablement un échec : JSON invalide, arguments manquants ou mal formatés, ou erreur renvoyée par le serveur. Notez le type d'échec.

### Q5.7 — Analyser l'échec

Pourquoi cette tâche est-elle plus difficile pour votre modèle que la recherche dans la documentation (Partie 4) ou l'heure (Q5.2) ? Appuyez-vous sur le nombre d'outils, la longueur de leurs descriptions et le schéma des arguments. Que changeriez-vous pour améliorer le résultat ?

Indication : comparez le nombre d'arguments et leur format avec ceux de `search_docs` et de l'outil d'heure.

Résultat attendu : plusieurs outils et arguments obligatoires, formats précis, descriptions longues, petit modèle de 0.5B. Pistes d'amélioration : un modèle plus gros, un exemple complet dans le prompt, un seul outil exposé, ou une couche de validation des arguments.

---

## Partie 6 — Bilan

### Q6.1 — Tableau récapitulatif

Complétez le tableau suivant d'après vos observations.

| Serveur | Transport | Qui l'a écrit ? | Outils utilisés avec succès ? | Limite observée |
|---|---|---|---|---|
| Documentation locale | ... | ... | ... | ... |
| Heure | ... | ... | ... | ... |
| Vols (Kiwi.com) | ... | ... | ... | ... |

Indication : remplissez la colonne « Outils utilisés avec succès ? » avec oui, non ou en partie, d'après vos essais.

Résultat attendu : documentation locale : `stdio`, fournie par l'énoncé, oui ou en partie ; heure : `stdio`, un tiers, oui ou en partie ; vols : `streamable_http`, un tiers, probablement non avec un petit modèle.

### Q6.2 — Conclure

Résumez ce que vous avez appris sur MCP : ce qu'il standardise, ce qu'il ne règle pas, et ce que vous avez dû écrire vous-même. Proposez une idée de serveur MCP utile pour vos études (par exemple : accès à vos notes de cours, ou à un emploi du temps).

Indication : citez au moins une différence entre un outil `@tool` du TP2 et un outil MCP.

Résultat attendu : une conclusion écrite d'une dizaine de lignes.

---

## Pour aller plus loin

- Transformer l'outil `web_search` du TP2 en outil MCP, en écrivant votre propre serveur sur le modèle du fichier fourni.
- Ajouter un deuxième serveur dans le même `MultiServerMCPClient` (par exemple le serveur local et le serveur d'heure), et observer la liste d'outils combinée.
- Remplacer Qwen 0.5B par `Qwen/Qwen2.5-1.5B-Instruct` et comparer la fiabilité des demandes d'outil sur les trois serveurs.
- Ajouter la mémoire de conversation (TP3) à la boucle asynchrone, avec un historique par conversation.

---

## Annexe — Fonctions et objets utilisés

| Élément | Définition | Exemple |
|---|---|---|
| `FastMCP("nom")` | Crée un serveur MCP. | `mcp = FastMCP("local_server")` |
| `@mcp.tool()` | Transforme une fonction Python en outil exécutable par un LLM via MCP. | `@mcp.tool()` au-dessus de `def search_docs(query: str) -> str:` |
| `@mcp.resource("adresse")` | Publie une valeur comme ressource. | `@mcp.resource("docs://overview")` |
| `@mcp.prompt()` | Publie une fonction comme prompt. | `@mcp.prompt()` au-dessus de `def prompt() -> str:` |
| `mcp.run(transport="stdio")` | Démarre le serveur. | `mcp.run(transport="stdio")` |
| `MultiServerMCPClient({...})` | Client qui se connecte à un ou plusieurs serveurs. | `MultiServerMCPClient({"s": {"transport": "stdio", "command": "python", "args": ["x.py"]}})` |
| `await client.get_tools()` | Récupère les outils des serveurs, convertis en outils LangChain. | `tools = await client.get_tools()` |
| `await client.get_resources(serveur)` | Récupère les ressources d'un serveur (liste de `Blob`). | `await client.get_resources("local_server")` |
| `await client.get_prompt(serveur, nom)` | Récupère un prompt (liste de messages). | `await client.get_prompt("local_server", "prompt")` |
| `await outil.ainvoke(args)` | Exécute un outil de façon asynchrone. | `await search.ainvoke({"query": "mcp"})` |
| `await agent.ainvoke(entrée)` | Lance un agent de façon asynchrone. | `await agent.ainvoke({"messages": [m]})` |
| `async def` / `await` | Déclare et attend une coroutine. | `result = await add_later(2, 3)` |
| `Blob` | Objet qui contient des données brutes avec leur type, leur encodage et des métadonnées. | `resources[0]` |
| `langchain-mcp-adapters` | Bibliothèque qui convertit les outils d'un serveur MCP en outils LangChain. | `from langchain_mcp_adapters.client import MultiServerMCPClient` |
| `sys.executable` | Chemin de l'interpréteur Python courant. | `"command": sys.executable` |
| `dir(objet)`, `help(objet)` | Listent les attributs et affichent la documentation d'un objet. | `dir(resources[0])` |
| `pprint(x)` | Affiche un objet complexe de façon lisible. | `pprint(flight_tool.args)` |

---

