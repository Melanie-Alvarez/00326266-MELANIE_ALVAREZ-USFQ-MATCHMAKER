import os
import json
import time
import re
import base64
from pathlib import Path
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from playwright.sync_api import sync_playwright, TimeoutError as PwTimeout

# =========================
# Configuración global
# =========================
load_dotenv()
BASE = "https://research.usfq.edu.ec"
YEAR_MIN, YEAR_MAX = 2021, 2025

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
YEAR_RE  = re.compile(r"\b(19|20)\d{2}\b")

# =========================
# Utilidades
# =========================
def absolute(href: str) -> str:
    return urljoin(BASE, href)

def deobfuscate_email(txt: str | None) -> str | None:
    if not txt:
        return None
    clean = txt.replace("encryptedA()", "@").replace("encryptedDot()", ".")
    clean = re.sub(r"[\(\);]", "", clean)
    m = EMAIL_RE.search(clean)
    return m.group(0) if m else None

def read_profile_urls(file_path: str) -> list[str]:
    with open(file_path, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def fetch_text_requests(url: str, timeout: int = 30) -> str:
    headers = {
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                       "AppleWebKit/537.36 (KHTML, like Gecko) "
                       "Chrome/124.0.0.0 Safari/537.36"),
        "Accept": "application/rss+xml, application/atom+xml, application/xml;q=0.9, text/xml;q=0.8, */*;q=0.7",
        "Accept-Language": "es-EC,es;q=0.9,en;q=0.8",
        "Cache-Control": "no-cache",
    }
    resp = requests.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    return resp.text

def fetch_html_playwright(url: str, wait_selector: str | None = None, timeout_ms: int = 90000) -> str:
    """
    Carga la página con Playwright, hace 2 intentos, espera a que el selector esté en el DOM (state='attached')
    y maneja challenges simples (Cloudflare / “Just a moment…”).

    Si después de 2 intentos sigue fallando (timeout, DNS, etc.), devuelve "" para que la capa superior
    pueda decidir saltar esa URL sin botar todo el proceso.
    """
    from playwright._impl._errors import Error as PwError  # import local para no romper otros usos

    last_html = ""

    with sync_playwright() as p:
        browser = p.chromium.launch(
            headless=True,
            args=["--disable-blink-features=AutomationControlled"]
        )
        ctx = browser.new_context(
            user_agent=("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/124.0.0.0 Safari/537.36"),
            java_script_enabled=True,
            viewport={"width": 1366, "height": 900},
            locale="es-EC",
            extra_http_headers={
                "Accept-Language": "es-EC,es;q=0.9,en;q=0.8",
                "Cache-Control": "no-cache",
            },
        )
        page = ctx.new_page()

        for attempt in range(2):
            try:
                print(f"[Playwright] Fetching {url} (attempt {attempt+1}/2)")
                page.goto(url, wait_until="networkidle", timeout=timeout_ms)
                if wait_selector:
                    page.wait_for_selector(wait_selector, state="attached", timeout=timeout_ms)
                page.wait_for_timeout(300)
                last_html = page.content()

                # detección básica de challenge
                title = page.title()
                if "Just a moment" in title or "__cf_chl_" in last_html:
                    page.wait_for_timeout(1500)
                    page.reload(wait_until="networkidle", timeout=timeout_ms)
                    last_html = page.content()

                # si llegamos aquí, todo bien
                break

            except (PwTimeout, PwError, Exception) as e:
                print(f"[Playwright] Error cargando {url} (attempt {attempt+1}/2): {e}")
                # Si es el primer intento, probamos una vez más
                if attempt == 0:
                    continue
                else:
                    # Segundo fallo: devolvemos HTML vacío para que arriba se pueda saltar la URL
                    last_html = ""
                    break

        ctx.close()
        browser.close()
        return last_html

def dump_debug_html(html: str, name: str):
    Path("debug").mkdir(exist_ok=True)
    p = Path("debug") / name
    p.write_text(html, encoding="utf-8")
    print(f"[debug] HTML guardado en {p.resolve()}")

# =========================
# Fallback RSS/Atom sin Playwright
# =========================
def fetch_publications_via_rss(publications_url: str) -> list[dict]:
    candidates = [
        publications_url.rstrip("/") + "/?format=rss",
        publications_url.rstrip("/") + "/?format=atom",
    ]
    for rss_url in candidates:
        try:
            xml_text = fetch_text_requests(rss_url, timeout=30)
        except Exception as e:
            print(f"[RSS] No se pudo descargar {rss_url}: {e}")
            continue

        soup = BeautifulSoup(xml_text, "xml")
        pubs: list[dict] = []

        items = soup.find_all("item")  # RSS
        if items:
            for item in items:
                title = item.title.get_text(strip=True) if item.title else None
                link = item.link.get_text(strip=True) if item.link else None
                if not link:
                    guid = item.find("guid")
                    if guid and guid.get_text(strip=True):
                        link = guid.get_text(strip=True)
                if title and link:
                    pubs.append({"title": title, "hyperlink": link})
        else:
            # Atom
            entries = soup.find_all("entry")
            for entry in entries:
                title = entry.title.get_text(strip=True) if entry.title else None
                link_tag = entry.find("link")
                href = link_tag.get("href") if link_tag and link_tag.has_attr("href") else None
                if title and href:
                    pubs.append({"title": title, "hyperlink": href})

        if pubs:
            print(f"[RSS] Extraídas {len(pubs)} publicaciones desde {rss_url}")
            return pubs

        # Último recurso: parsear como HTML
        soup_html = BeautifulSoup(xml_text, "lxml")
        items = soup_html.find_all("item")
        if items:
            pubs_html = []
            for item in items:
                title = item.title.get_text(strip=True) if item.title else None
                link = item.link.get_text(strip=True) if item.link else None
                if title and link:
                    pubs_html.append({"title": title, "hyperlink": link})
            if pubs_html:
                print(f"[RSS-HTML] Extraídas {len(pubs_html)} publicaciones desde {rss_url}")
                return pubs_html

    print("[RSS] No fue posible obtener publicaciones desde RSS/Atom.")
    return []

def clean_text_blocks(soup: BeautifulSoup) -> list[str]:
    blocks = []
    # Secciones más probables primero
    for sel in [
        "section", "[role='main']", ".content", ".contenido", ".profile", ".perfil",
        ".education", "#education", ".about", ".bio", ".cv"
    ]:
        for root in soup.select(sel):
            for el in root.select("li, p"):
                txt = el.get_text(" ", strip=True)
                if txt and len(txt) > 6:
                    blocks.append(re.sub(r"\s+", " ", txt))
    # Fallback global
    if len(blocks) < 3:
        big = soup.get_text(" ", strip=True)
        for chunk in re.split(r"(?<=[.!?])\s+", big):
            if len(chunk) > 20:
                blocks.append(chunk.strip())
    # Dedupe
    seen, out = set(), []
    for b in blocks:
        if b not in seen:
            seen.add(b)
            out.append(b)
    return out

# =========================
# Extractores de USFQ
# =========================
def extract_main_profile(profile_url: str) -> dict:
    print(f"Visiting main profile page: {profile_url}")
    html = fetch_html_playwright(profile_url, wait_selector="h1")
    soup = BeautifulSoup(html, "lxml")

    # Nombre
    name_el = soup.find("h1")
    name = name_el.get_text(strip=True) if name_el else None

    # Email con data-md5 (base64 de 'mailto:')
    email = None
    a_mail = soup.select_one("li.emails a.email")
    if a_mail and a_mail.has_attr("data-md5"):
        try:
            decoded = base64.b64decode(a_mail["data-md5"]).decode("utf-8", errors="ignore")
            if decoded.lower().startswith("mailto:"):
                decoded = decoded[len("mailto:"):]
            email = decoded if EMAIL_RE.search(decoded or "") else None
        except Exception:
            email = None
    if not email and a_mail:
        text_guess = a_mail.get_text(" ", strip=True)
        email = deobfuscate_email(text_guess)
    if not email:
        a_mailto = soup.select_one("a[href^='mailto:']")
        if a_mailto:
            email = deobfuscate_email(a_mailto["href"].replace("mailto:", ""))

    # ======================
    # 📸 EXTRAER URL DE IMAGEN
    # ======================
    img_url = None
    img = soup.select_one("section.profile picture img")
    if img and img.has_attr("src"):
        raw_src = img["src"].strip()
        img_url = urljoin(BASE, raw_src)

    return {
        "name": name,
        "email": email,
        "url_image": img_url,
    }


def extract_areas_of_interest(profile_url: str) -> list[str]:
    fingerprint_url = profile_url.rstrip("/") + "/fingerprints/"
    print(f"Visiting fingerprint page: {fingerprint_url}")
    html = fetch_html_playwright(fingerprint_url, wait_selector="ol.concept_listing, .fingerprint")
    soup = BeautifulSoup(html, "lxml")

    tags = set()
    for span in soup.select("ol.concept_listing span.concept"):
        tag = span.get_text(strip=True)
        if tag:
            tags.add(tag)

    if not tags:
        for sel in [".fingerprint .keyword", ".keywords a", ".keywords li", ".cloud a"]:
            for el in soup.select(sel):
                t = el.get_text(" ", strip=True)
                if t:
                    t = re.sub(r"\s+", " ", t).strip()
                    tags.add(t)

    return sorted(tags)

def extract_publications(profile_url: str) -> list[dict]:
    publications_url = profile_url.rstrip("/") + "/publications/"
    print(f"Visiting publications page: {publications_url}")

    try:
        html = fetch_html_playwright(
            publications_url,
            wait_selector="ul.list-results"
        )
        soup = BeautifulSoup(html, "lxml")

        results_ul = soup.select_one("ul.list-results")
        if not results_ul:
            print("No <ul class='list-results'> encontrado, usando fallback RSS…")
            return fetch_publications_via_rss(publications_url)

        publications: list[dict] = []
        for a in results_ul.select("li.list-result-item h3.title a[href]"):
            title = a.get_text(strip=True)
            href = a["href"]
            if href.startswith("/"):
                href = absolute(href)
            publications.append({"title": title, "hyperlink": href})

        if not publications:
            print("Lista vacía en HTML, usando fallback RSS…")
            return fetch_publications_via_rss(publications_url)

        print(f"Total publications extracted (HTML): {len(publications)}")
        return publications

    except Exception as e:
        print(f"[extract_publications] Error {e}. Usando fallback RSS…")
        return fetch_publications_via_rss(publications_url)

def extract_publication_details(publication_url: str) -> dict:
    print(f"Visiting publication detail page: {publication_url}")
    html = fetch_html_playwright(publication_url, wait_selector="h1")
    if not html:
        raise RuntimeError(f"No se pudo cargar la página de la publicación: {publication_url}")

    soup = BeautifulSoup(html, "lxml")

    # Título
    h1 = soup.find("h1")
    title = h1.get_text(strip=True) if h1 else None

    # Resumen / Abstract
    abstract = None
    for h in soup.select("h2, h3, strong"):
        txt = h.get_text(" ", strip=True).lower()
        if txt in ("resumen", "abstract", "summary"):
            parent = h.find_parent()
            if parent:
                abstract = parent.get_text(" ", strip=True)
            break
    if abstract:
        abstract = re.sub(r"\s+", " ", abstract).strip()

    # Acceder al documento
    link = None
    sec = None
    for h in soup.select("h2, h3, strong"):
        txt = h.get_text(" ", strip=True).lower()
        if "acceder al documento" in txt or "access document" in txt:
            sec = h.find_parent()
            break
    if sec:
        a = sec.select_one("a[href^='http']")
        if a:
            link = a["href"]

    # Año (Citar esto)
    year = None
    cite_text = ""
    for h in soup.select("h2, h3, strong"):
        if "citar esto" in h.get_text(" ", strip=True).lower():
            parent = h.find_parent()
            if parent:
                cite_text = parent.get_text(" ", strip=True)
            break
    m = re.search(r"\b(20[12]\d)\b", cite_text) or re.search(r"\b(20\d{2})\b", soup.get_text(" ", strip=True))
    if m:
        year = int(m.group(1))

    return {"title": title, "abstract": abstract, "link": link, "year": year, "_src": publication_url}

# =========================
# Pipeline principal
# =========================
def run(profile_urls_file: str, out_path: str):
    profile_urls = read_profile_urls(profile_urls_file)
    print(f"Starting extraction for {len(profile_urls)} profiles...")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    profiles_output = []
    for idx, profile_url in enumerate(profile_urls, 1):
        print(f"\n--- Processing profile {idx}/{len(profile_urls)}: {profile_url} ---")

        # Perfil principal
        profile = extract_main_profile(profile_url)
        print(f"Extracted name: {profile.get('name')}")
        print(f"Extracted email: {profile.get('email')}")
        print(f"Extracted image: {profile.get('url_image')}")

        # 🔹 ASIGNAR ID ESTABLE AL PERFIL
        profile_id = f"prof_{idx:04d}"   # prof_0001, prof_0002, ...
        profile["prof_id"] = profile_id

        # Áreas de interés
        areas = extract_areas_of_interest(profile_url)
        print(f"Extracted areas_of_interest ({len(areas)}): {areas[:5]}{'...' if len(areas)>5 else ''}")
        profile["areas_of_interest"] = areas

        # Publicaciones
        pubs = extract_publications(profile_url)
        print(f"Found {len(pubs)} publications in list page.")

        # Detalle por publicación
        scientific = []
        seen_titles = set()
        for pidx, pub in enumerate(pubs, 1):
            pub_url = pub.get("hyperlink")
            if not pub_url:
                continue
            try:
                detail = extract_publication_details(pub_url)
            except Exception as e:
                print(f"  ⚠️ Error accediendo a detalle de {pub_url}: {e}, saltando…")
                continue
            y = detail.get("year")
            if y is not None and not (YEAR_MIN <= y <= YEAR_MAX):
                continue

            key = (detail.get("title") or "").strip().casefold()
            if key and key in seen_titles:
                continue
            seen_titles.add(key)

            scientific.append({
                "title": detail.get("title"),
                "abstract": detail.get("abstract"),
                "link": detail.get("link"),
                "year": detail.get("year")
            })

            time.sleep(1)

        profile["scientific_production"] = scientific

        # Fuentes
        profile["source_urls"] = {"primary": profile_url}

        if profile.get("name"):
            profiles_output.append(profile)
            print(f"Profile extracted and added: {profile.get('name')}")
        else:
            print(f"Profile at {profile_url} missing name, skipped.")

        time.sleep(1)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(profiles_output, f, ensure_ascii=False, indent=2)

    print(f"\nExtracted {len(profiles_output)} profiles. Saved to {out_path}")

# =========================
# Entry point
# =========================
if __name__ == "__main__":
    profiles_txt = "profile_urls.txt"
    output_json = "data/perfiles_oficial.json"
    run(profiles_txt, output_json)