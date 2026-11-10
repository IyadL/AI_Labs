# TP1 — Découverte de n8n et des fonctionnalités clés

## Objectif

À la fin de ce TP, on saura :

- Installer et exécuter n8n localement avec une seule commande `docker run`
- Passer du conteneur en état Up à l'interface de travail et ouvrir un workflow vide
- Utiliser un Manual Trigger et un node Edit Fields (Set) pour créer et manipuler des données
- Effectuer des transformations de texte (nettoyage d'espaces, comptage, mise en forme)
- Interroger une API HTTP publique et manipuler la réponse JSON
- Utiliser un node IF pour aiguiller les données selon une condition
- Traiter une liste de plusieurs éléments sans boucle de code
- Configurer un Webhook avec le mode Respond adapté et analyser les paramètres d'URL
- Planifier une exécution récurrente avec un Schedule Trigger
- Documenter un workflow avec Sticky Note et Notes, puis l'exporter et l'importer en JSON

---

## Machine nécessaire

| Élément | Minimum | Recommandé |
|---|---|---|
| Système d'exploitation | Windows 10/11 (64 bits), macOS récent, Linux | Idem |
| RAM | 4 Go | 8 Go |
| Espace disque libre | 5 Go | 10 Go |
| Logiciels requis | Docker Desktop (ou Docker Engine sous Linux), navigateur récent | Idem |
| Connexion Internet | Requise pour télécharger l'image Docker et interroger l'API HTTP | Idem |

---

## Vocabulaire de base

| Terme | Définition |
|---|---|
| Workflow | Enchaînement de nodes reliés par des connections dans n8n |
| Node | Bloc réalisant une action précise (déclenchement, transformation, appel réseau) |
| Canvas | Espace graphique où l'on dépose et connecte les nodes |
| Trigger | Node de départ qui démarre le workflow sur un événement ou une action manuelle |
| Item | Objet JSON transporté entre les nodes le long du workflow |
| Expression | Formule JavaScript entre doubles accolades `{{ ... }}` pour lire ou transformer un champ |
| API | Interface permettant à n8n d'échanger des données avec un service externe via HTTP |
| Webhook | Point d'entrée HTTP exposé par n8n pour déclencher un workflow lors d'un appel externe |

---

## Questions

### Q1.1 — Installation de n8n avec Docker et ouverture d'un workflow vide

Ce premier exercice met en place l'environnement d'exécution de n8n et permet d'accéder au canvas vierge pour démarrer les automatisations.

Énoncé :

1. Ouvrir un terminal (PowerShell sous Windows, Terminal sous macOS ou Linux).
2. Vérifier que Docker est opérationnel :

```bash
docker --version
```

3. Créer un volume persistant nommé `n8n_data` pour conserver les workflows et configurations :

```bash
docker volume create n8n_data
```

4. Lancer le conteneur n8n en arrière-plan avec la commande standard suivante :

```bash
docker run -d --name n8n -p 5678:5678 -v n8n_data:/home/node/.n8n docker.n8n.io/n8nio/n8n
```

5. Vérifier que le conteneur est en cours d'exécution :

```bash
docker ps
```

Le statut doit indiquer `Up`.
6. Ouvrir un navigateur et naviguer vers l'URL `http://localhost:5678`.
7. À la première ouverture, renseigner l'e-mail et le mot de passe pour créer le compte administrateur local.
8. Sur l'écran d'accueil, cliquer sur **« Create Workflow »** (ou **« New workflow »**) pour afficher le canvas vierge.

Indication : Un statut Docker `Up` signifie uniquement que le service tourne. L'accès à n8n s'effectue en ouvrant manuellement le port exposé dans le navigateur web à l'adresse `http://localhost:5678`.

Résultat attendu : Une page blanche de canvas avec le bouton central « Add first step... », prête à recevoir des nodes.

Validation : Recharger la page web `http://localhost:5678` et vérifier que la session reste ouverte sur le canvas sans erreur de connexion.

---

### Q1.2 — Premier workflow : Manual Trigger et Edit Fields (Set)

On construit la structure minimale d'un workflow pour comprendre le rôle d'un trigger et d'un node de création de données.

Énoncé :

1. Sur le canvas vierge, cliquer sur **« Add first step... »** (ou le `+` au centre).
2. Rechercher et sélectionner **« Manual Trigger »**.
3. Cliquer sur le `+` à la sortie du node Manual Trigger pour ouvrir le catalogue d'actions.
4. Rechercher et sélectionner **« Edit Fields (Set) »** (nommé `Set` sur les versions antérieures).
5. Dans le panneau de configuration du node Edit Fields, cliquer sur **« Add Field »** et renseigner :
   - Mode : Fixed
   - Name : `message`
   - Value : `  bonjour depuis n8n  ` (avec des espaces au début et à la fin)
6. Cliquer sur **« Back to canvas »**, puis cliquer sur le bouton **« Test step »** ou **« Execute workflow »** en bas de l'écran.

Indication :
- Un **Manual Trigger** déclenche le workflow manuellement lorsque l'on clique sur le bouton d'exécution dans n8n.
- Un node **Edit Fields (Set)** définit, modifie ou supprime des champs dans l'item JSON transmis au node suivant.

Résultat attendu : Le node Edit Fields affiche un badge vert `1 item`. Dans son panneau de sortie (OUTPUT), l'item contient :

```json
{
  "message": "  bonjour depuis n8n  "
}
```

Validation : Vérifier dans l'onglet OUTPUT du node Edit Fields que le champ `message` est bien présent sous forme de chaîne de caractères.

---

### Q1.3 — Utilisation du drag-and-drop depuis INPUT > Schema et lecture d'expression

On apprend à chaîner les données sans écrire de code manuellement en utilisant l'inspecteur de schéma de n8n.

Énoncé :

1. Cliquer sur le `+` à la sortie du premier node Edit Fields pour ajouter un second node **« Edit Fields (Set) »**.
2. Revenir sur le canvas. Faire un clic droit sur ce nouveau node, sélectionner **« Rename »** et le renommer en `Affichage`. (Ne pas double-cliquer sur le titre).
3. Ouvrir le node `Affichage`. Dans le panneau gauche **INPUT**, cliquer sur la vue **« Schema »**.
4. Cliquer sur **« Add Field »** dans le panneau central :
   - Name : `copie`
5. Depuis le panneau gauche sous **INPUT > Schema**, faire un glisser-déposer (drag-and-drop) du champ `message` directement dans la zone de saisie du champ **Value**.
6. Observer l'expression automatiquement insérée par n8n.
7. Passer le mode de la Value en **Expression** et remplacer la syntaxe si nécessaire par l'expression standard :

```javascript
{{ $json.message }}
```

8. Exécuter le workflow en cliquant sur **« Execute workflow »**.

Indication : L'inspecteur **INPUT > Schema** affiche la structure hiérarchique de l'item reçu. Glisser un élément depuis ce schéma permet à n8n de construire automatiquement la syntaxe d'accès au champ.

Résultat attendu : La sortie du node `Affichage` contient deux champs identiques :

```json
{
  "message": "  bonjour depuis n8n  ",
  "copie": "  bonjour depuis n8n  "
}
```

Validation : Le champ `copie` contient la valeur exacte du champ `message`.

---

### Q1.4 — Transformations de données utiles

On effectue des manipulations réalistes sur des chaînes de caractères pour préparer des données exploitables.

Énoncé :

1. Ajouter un node **« Edit Fields (Set) »** après le node `Affichage`.
2. Faire un clic droit sur le node, sélectionner **« Rename »** et le nommer `Transformations`.
3. Ajouter les quatre champs suivants en sélectionnant pour chacun le mode **Expression** (icône `fx` ou bascule Expression) :

| Name | Type | Expression à saisir |
|---|---|---|
| `message_nettoye` | String | `{{ $json.message.trim() }}` |
| `longueur` | Number | `{{ $json.message.trim().length }}` |
| `premiere_lettre_maj` | String | `{{ $json.message.trim().charAt(0).toUpperCase() + $json.message.trim().slice(1) }}` |
| `texte_complet` | String | `{{ "Notification (" + $json.message.trim().length + " car.) : " + $json.message.trim() }}` |

4. Exécuter le workflow.

Indication :
- `.trim()` supprime les espaces superflus aux extrémités de la chaîne.
- `.length` renvoie le nombre de caractères.
- `.charAt(0).toUpperCase() + .slice(1)` met la première lettre en majuscule tout en conservant le reste.

Résultat attendu :

```json
{
  "message_nettoye": "bonjour depuis n8n",
  "longueur": 18,
  "premiere_lettre_maj": "Bonjour depuis n8n",
  "texte_complet": "Notification (18 car.) : bonjour depuis n8n"
}
```

Validation : Vérifier que `longueur` vaut le nombre 18 et que `premiere_lettre_maj` commence par un `B` majuscule.

---

### Q1.5 — Appel d'une API HTTP publique

On remplace les données statiques en interrogeant un service web externe via le protocole HTTP.

Énoncé :

1. Créer un nouveau workflow nommé `TP1 - API HTTP`.
2. Ajouter un **Manual Trigger**.
3. Ajouter un node **« HTTP Request »**.
4. Configurer les paramètres du node :
   - Method : `GET`
   - URL : `https://api.chucknorris.io/jokes/random`
   - Authentication : `None`
5. Exécuter le node en cliquant sur **« Test step »**.

Indication : Une API (Application Programming Interface) permet d'obtenir des données dynamiques au format JSON via une simple requête web `GET`. L'URL `https://api.chucknorris.io/jokes/random` fournit un objet JSON contenant une blague courte dans le champ `value` et des catégories éventuelles dans le tableau `categories`.

Résultat attendu : Un item JSON contenant notamment :

```json
{
  "categories": [],
  "created_at": "2020-01-05 13:42:26.991637",
  "icon_url": "https://api.chucknorris.io/img/avatar/chuck-norris.png",
  "id": "cLfxGaLpQ7OSYgjAL4gBKw",
  "url": "https://api.chucknorris.io/jokes/cLfxGaLpQ7OSYgjAL4gBKw",
  "value": "..."
}
```

Validation : Vérifier dans l'onglet OUTPUT que le champ `value` contient une chaîne de caractères non vide.

---

### Q1.6 — Normalisation et assemblage du message

On extrait le champ utile reçu de l'API pour construire une phrase structurée prête à la diffusion.

Énoncé :

1. À la suite du node HTTP Request, ajouter un node **« Edit Fields (Set) »**.
2. Faire un clic droit sur le node, choisir **« Rename »** et le nommer `Mise en forme`.
3. Ajouter deux champs en mode Expression :
   - Name : `texte_citation`, Expression : `{{ $json.value }}`
   - Name : `notification`, Expression : `{{ "Fact du jour : " + $json.value + " [Longueur : " + $json.value.length + "]" }}`
4. Exécuter le workflow.

Indication : L'opérateur `+` permet de concaténer des chaînes statiques et des expressions dynamiques issues de l'item JSON courant.

Résultat attendu : L'item en sortie contient les deux champs :

```json
{
  "texte_citation": "Chuck Norris can see around corners.",
  "notification": "Fact du jour : Chuck Norris can see around corners. [Longueur : 36]"
}
```

Validation : Le champ `notification` contient le préfixe `Fact du jour : ` suivi de la valeur et de la longueur entre crochets.

---

### Q1.7 — Aiguillage conditionnel avec le node IF

On intègre une prise de décision automatique pour router les données vers des branches différentes selon leur taille.

Énoncé :

1. Ajouter un node **« IF »** après le node `Mise en forme`.
2. Dans le node IF, configurer la première condition :
   - Type de condition : `Number`
   - Value 1 : `{{ $json.texte_citation.length }}` (en mode Expression)
   - Operation : `Larger than` (ou `Greater than`)
   - Value 2 : `80`
3. Observer les deux sorties du node IF : la sortie supérieure **true** et la sortie inférieure **false**.
4. Connecter à la sortie **true** un node Edit Fields nommé `Format Long` avec :
   - Name : `type_format`, Value : `Texte long (> 80 car.)`
5. Connecter à la sortie **false** un node Edit Fields nommé `Format Court` avec :
   - Name : `type_format`, Value : `Texte court (<= 80 car.)`
6. Exécuter le workflow plusieurs fois pour observer l'activation alternative des deux branches selon la longueur de la citation reçue.

Indication : Le node IF évalue la condition booléenne : si elle est satisfaite, l'item circule sur la branche `true` ; sinon, il circule sur la branche `false`.

Résultat attendu : Un seul des deux nodes `Format Long` ou `Format Court` reçoit l'item et affiche un badge vert `1 item`.

Validation : Vérifier que si `texte_citation.length` est inférieur ou égal à 80, l'item se trouve dans `Format Court`.

---

### Q1.8 — Traitement d'une liste de plusieurs éléments (Itération sans boucle)

On apprend comment n8n gère nativement les tableaux d'objets sans nécessiter l'écriture de boucle `for`.

Énoncé :

1. Créer un nouveau workflow nommé `TP1 - Liste citations`.
2. Ajouter un **Manual Trigger**.
3. Ajouter un node **« HTTP Request »** :
   - Method : `GET`
   - URL : `https://zenquotes.io/api/quotes`
4. Exécuter le node HTTP Request. Observer que la réponse est un tableau contenant 50 citations.
5. Ajouter à la suite un node **« Edit Fields (Set) »** nommé `Filtrer champs` :
   - Name : `citation`, Expression : `{{ $json.q }}`
   - Name : `auteur`, Expression : `{{ $json.a }}`
6. Exécuter le workflow.

Indication : Lorsqu'un node reçoit un tableau de plusieurs items JSON, n8n applique automatiquement le traitement du node suivant à chaque item de manière unitaire.

Résultat attendu : Le node `Filtrer champs` affiche `50 items` en sortie. Chaque item contient les deux champs `citation` et `auteur`.

Validation : Cliquer sur l'OUTPUT du node `Filtrer champs` et naviguer entre les items `1` et `2` pour constater que chacun correspond à une citation distincte.

---

### Q1.9 — Réception et réponse HTTP avec le node Webhook

On expose un point de terminaison HTTP sur n8n pour déclencher un workflow depuis l'extérieur et retourner une réponse personnalisée.

Énoncé :

1. Créer un nouveau workflow nommé `TP1 - Webhook API`.
2. Ajouter un node **« Webhook »** en premier node.
3. Configurer les paramètres du Webhook :
   - HTTP Method : `GET`
   - Path : `bonjour`
   - Respond : `Using 'Respond to Webhook' Node`
4. Ajouter après le Webhook un node **« Edit Fields (Set) »** nommé `Formater Reponse` :
   - Name : `reponse_texte`
   - Expression :

```javascript
{{ "Bonjour " + ($json.query.prenom || "inconnu") + " !" }}
```

5. Ajouter après `Formater Reponse` un node **« Respond to Webhook »** :
   - Respond With : `JSON`
   - Response Body (en mode Expression) :

```javascript
{{ { "message": $json.reponse_texte, "statut": "succes" } }}
```

6. Ouvrir le node Webhook, copier la **Test URL** (ex. `http://localhost:5678/webhook-test/bonjour`).
7. Cliquer sur le bouton **« Listen for test event »** en bas du canvas.
8. Ouvrir un nouvel onglet de navigateur et accéder à l'URL suivante :
   `http://localhost:5678/webhook-test/bonjour?prenom=Amina`

Indication :
- **Webhook** : Crée une URL d'écoute. Toute requête HTTP reçue sur cette adresse démarre le workflow en injectant les en-têtes et paramètres dans l'item.
- **Path (`bonjour`)** : Définit le segment final de l'URL pour identifier la ressource.
- **Options de Respond** :
  - `Immediately` : Renvoie immédiatement un code 200 sans attendre les nodes suivants.
  - `When Last Node Finishes` : Attend la fin complète du workflow et renvoie le dernier item.
  - `Using 'Respond to Webhook' Node` : Délègue à un node dédié le contrôle précis du code HTTP, des en-têtes et du corps de réponse.
- **`($json.query.prenom || "inconnu")`** : Lit le paramètre d'URL `prenom` transmis après le `?`. L'opérateur `||` applique la valeur de repli `"inconnu"` si le paramètre est absent ou vide.

Résultat attendu : Le navigateur affiche la réponse JSON :

```json
{
  "message": "Bonjour Amina !",
  "statut": "succes"
}
```

Validation : Répéter l'opération en appelant `http://localhost:5678/webhook-test/bonjour` sans paramètre. La réponse doit afficher `"message": "Bonjour inconnu !"`.

---

### Q1.10 — Planification temporelle avec Schedule Trigger

On configure l'exécution récurrente et autonome d'une tâche à heure fixe.

Énoncé :

1. Créer un nouveau workflow nommé `TP1 - Planificateur`.
2. Ajouter un node **« Schedule Trigger »**.
3. Configurer les paramètres de planification :
   - Trigger Interval : `Days` (fréquence journalière)
   - Days Between Triggers : `1` (tous les jours)
   - Trigger at Hour : `9` (signifie 9:00 AM sur une échelle de 24h ; 9:00 PM correspondrait à 21)
   - Trigger at Minute : `0`
4. Ajouter après le Schedule Trigger un node **« Edit Fields (Set) »** nommé `Creation Rapport` :
   - Name : `rapport`
   - Mode : Expression
   - Value :

```javascript
Rapport automatique genere a {{ new Date().toISOString() }}
```

5. Tester le déclenchement en cliquant sur le bouton **« Test step »** (ou « Execute workflow »).

Indication :
- `Trigger Interval = Days`, `Days Between Triggers = 1`, `Trigger at Hour = 9` : Définit une exécution quotidienne à 09h00 du matin.
- `new Date().toISOString()` génère l'horodatage courant standardisé au format ISO 8601 (ex. `2026-11-08T09:00:00.000Z`).

Résultat attendu :

```json
{
  "rapport": "Rapport automatique genere a 2026-11-08T09:00:00.000Z"
}
```

Validation : Le champ `rapport` contient la date et l'heure courantes au format ISO terminant par `Z`.

---

### Q1.11 — Documentation, Export et Import de workflow

On structure le workflow sur le canvas et on sauvegarde le flux sous forme de fichier portable.

Énoncé :

1. Dans le workflow `TP1 - Planificateur`, faire un clic droit sur le canvas et sélectionner **« Add sticky note »**.
2. Saisir à l'intérieur : `Tâche planifiée : exécution quotidienne à 09h00 et génération du rapport horodaté.`
3. Déplacer la note pour l'aligner au-dessus des nodes.
4. Faire un clic droit sur le node `Creation Rapport`, sélectionner **« Notes »** et ajouter : `Format UTC ISO standard`.
5. Cliquer sur le menu `...` en haut à droite de l'écran et sélectionner **« Download »**. Un fichier `.json` est téléchargé.
6. Créer un workflow vide nommé `TP1 - Import Test`, cliquer sur le menu `...` et choisir **« Import from File »**. Sélectionner le fichier `.json`.

Indication :
- **Sticky Note** : Bloc visuel flottant sur le canvas pour documenter une zone ou un groupe de nodes.
- **Node Notes** : Commentaire interne attaché spécifiquement à la configuration d'un node particulier.

Résultat attendu : Le workflow importé contient les nodes identiques, la Sticky Note sur le canvas et la note attachée au node.

Validation : Vérifier que le fichier JSON téléchargé s'ouvre dans un éditeur de texte et contient la clé `"nodes"`.

---

## Annexe TP1 — Nodes utilisés

| Node / Fonction | Rôle | Exemple de configuration |
|---|---|---|
| Manual Trigger | Déclenchement manuel par l'utilisateur | Aucun paramètre |
| Edit Fields (Set) | Déclaration et mise en forme de champs | Name: `msg`, Value: `texte` |
| HTTP Request | Émission de requêtes HTTP GET/POST | URL: `https://api.chucknorris.io/...` |
| IF | Aiguillage binaire selon condition | `{{ $json.val.length }} > 80` |
| Webhook | Point d'entrée HTTP public | Path: `bonjour`, Method: `GET` |
| Respond to Webhook | Corps de réponse envoyé à l'appelant Webhook | JSON: `{"statut": "ok"}` |
| Schedule Trigger | Déclencheur temporel programmé | Interval: `Days`, Hour: `9` |
| Sticky Note | Annotation visuelle sur le canvas | Documentation de groupe |
| `.trim()` | Nettoyage des espaces | `{{ $json.texte.trim() }}` |
| `new Date().toISOString()` | Date courante UTC | Horodatage d'exécution |

---


