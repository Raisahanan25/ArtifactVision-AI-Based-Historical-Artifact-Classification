
import requests
import re


# --------------------------------------------------
# 1. API CONNECTION
# --------------------------------------------------

session = requests.Session()

session.headers.update({
    "User-Agent": "ArtifactVision/1.0 (Museum Research Project)",
    "Accept": "application/json"
})

BASE_URL = "https://collectionapi.metmuseum.org/public/collection/v1"


# --------------------------------------------------
# 2. TEXT CLEANING
# --------------------------------------------------

def clean_text(value):

    if not value:
        return ""

    return re.sub(r"\s+", " ", str(value)).strip().lower()


def token_similarity(user_value, catalogue_value):

    user_words = set(clean_text(user_value).split())
    catalogue_words = set(clean_text(catalogue_value).split())

    if not user_words or not catalogue_words:
        return 0.0

    return len(user_words & catalogue_words) / len(user_words)


# --------------------------------------------------
# 3. CULTURE COMPATIBILITY
# --------------------------------------------------


def culture_is_compatible(user_culture, catalogue_culture):

    user_culture = clean_text(user_culture)
    catalogue_culture = clean_text(catalogue_culture)

    if not user_culture or not catalogue_culture:
        return True

    # Explicit Attic input must not match a Cypriot record.
    if "attic" in user_culture:
        return "attic" in catalogue_culture

    if "cypriot" in user_culture:
        return "cypriot" in catalogue_culture

    # Reject unrelated explicit culture labels.
    user_parts = {
        part.strip()
        for part in user_culture.split(",")
        if part.strip()
    }

    catalogue_parts = {
        part.strip()
        for part in catalogue_culture.split(",")
        if part.strip()
    }

    return bool(user_parts & catalogue_parts)

    # Compare explicit qualifiers when both contain them.
    # Example: Greek, Attic must not match Greek, Cypriot.
    if len(user_parts) > 1 and len(catalogue_parts) > 1:

        if user_parts[-1] != catalogue_parts[-1]:
            return False

    # Reject clearly unrelated single-part culture labels.
    elif len(user_parts) == 1 and len(catalogue_parts) == 1:

        if user_parts[0] != catalogue_parts[0]:
            return False

    return True


# --------------------------------------------------
# 4. CATALOGUE MATCH SCORE
# --------------------------------------------------

def calculate_match_score(artifact, record):

    user_object = artifact.get("Object Name", "")
    catalogue_object = record.get("objectName", "")

    # This variable must be defined before it is used.
    object_similarity = token_similarity(
        user_object,
        catalogue_object
    )

    # Reject weak object-type matches.
    if object_similarity < 0.5:
        return 0.0

    user_culture = artifact.get("Culture", "")
    catalogue_culture = record.get("culture", "")

    if not culture_is_compatible(
        user_culture,
        catalogue_culture
    ):
        return 0.0

    comparisons = [
        ("Medium", "medium", 2),
        ("Department", "department", 1),
        ("Object Date", "objectDate", 1),
        ("Culture", "culture", 2),
    ]

    total_score = object_similarity * 4
    total_weight = 4

    for input_field, record_field, weight in comparisons:

        user_value = artifact.get(input_field, "")

        if not user_value:
            continue

        similarity = token_similarity(
            user_value,
            record.get(record_field, "")
        )

        total_score += similarity * weight
        total_weight += weight

    return total_score / total_weight


# --------------------------------------------------
# 5. SEARCH THE MET MUSEUM CATALOGUE
# --------------------------------------------------

def search_met_catalogue(artifact, max_candidates=30):

    object_name = artifact.get("Object Name", "").strip()
    medium = artifact.get("Medium", "").strip()
    title = artifact.get("Title", "").strip()

    search_queries = []

    if object_name:
        search_queries.append(object_name)

    if object_name and medium:
        search_queries.append(f"{object_name} {medium}")

    if title and title.lower() not in [
        query.lower() for query in search_queries
    ]:
        search_queries.append(title)

    if not search_queries:

        return {
            "matched": False,
            "reason": "Not enough information to search.",
            "record": None
        }

    try:

        # Collect unique object IDs from search results.
        object_ids = []
        seen_ids = set()

        for query in search_queries:

            response = session.get(
                f"{BASE_URL}.1/search",
                params={
                    "q": query,
                    "limit": 20,
                    "offset": 0
                },
                timeout=20
            )

            response.raise_for_status()

            ids = response.json().get("objectIDs") or []

            for object_id in ids:

                if object_id not in seen_ids:

                    seen_ids.add(object_id)
                    object_ids.append(object_id)

        if not object_ids:

            return {
                "matched": False,
                "reason": "No catalogue records found.",
                "record": None
            }

        # Retrieve and score candidate records.
        candidates = []

        for object_id in object_ids[:max_candidates]:

            response = session.get(
                f"{BASE_URL}/objects/{object_id}",
                timeout=20
            )

            response.raise_for_status()

            record = response.json()

            score = calculate_match_score(
                artifact,
                record
            )

            candidates.append({
                "score": score,
                "record": record
            })

        if not candidates:

            return {
                "matched": False,
                "reason": "No catalogue candidates could be retrieved.",
                "record": None
            }

        candidates.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        best = candidates[0]

        # Conservative acceptance threshold.
        if best["score"] < 0.55:

            return {
                "matched": False,
                "reason": "No sufficiently similar catalogue record.",
                "record": None,
                "best_candidate_score": round(best["score"], 3),
                "candidates_checked": len(candidates)
            }

        record = best["record"]

        # Return selected catalogue information.
        return {
            "matched": True,
            "score": round(best["score"], 3),
            "candidates_checked": len(candidates),
            "source": "The Metropolitan Museum of Art",

            "record": {
                "object_id": record.get("objectID"),
                "title": record.get("title"),
                "object_name": record.get("objectName"),
                "culture": record.get("culture"),
                "period": record.get("period"),
                "object_date": record.get("objectDate"),
                "medium": record.get("medium"),
                "department": record.get("department"),
                "country": record.get("country"),
                "region": record.get("region"),
                "subregion": record.get("subregion"),
                "image": record.get("primaryImageSmall"),
                "object_url": record.get("objectURL"),
                "is_public_domain": record.get("isPublicDomain")
            }
        }

    except requests.RequestException as error:

        return {
            "matched": False,
            "reason": f"Catalogue connection failed: {error}",
            "record": None
        }
