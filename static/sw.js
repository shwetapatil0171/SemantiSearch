const CACHE_NAME = "semantisearch-v2";
const APP_SHELL = ["/", "/static/manifest.json"];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(APP_SHELL))
  );
  self.skipWaiting();
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys().then((keys) =>
      Promise.all(keys.filter((k) => k !== CACHE_NAME).map((k) => caches.delete(k)))
    )
  );
  self.clients.claim();
});

self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);

  // Intercept Android "Share -> SemantiSearch" PDF handoff
  if (event.request.method === "POST" && url.pathname === "/share-pdf") {
    event.respondWith(
      (async () => {
        const formData = await event.request.formData();
        const file = formData.get("pdf_file");
        if (file) {
          const cache = await caches.open("shared-pdfs");
          await cache.put(
            "/shared-latest.pdf",
            new Response(file, {
              headers: {
                "Content-Type": "application/pdf",
                "X-Filename": encodeURIComponent(file.name || "Shared_Notes.pdf")
              }
            })
          );
        }
        return Response.redirect("/?shared=1", 303);
      })()
    );
    return;
  }

  if (event.request.method !== "GET") return;

  event.respondWith(
    fetch(event.request)
      .then((response) => {
        const clone = response.clone();
        caches.open(CACHE_NAME).then((cache) => cache.put(event.request, clone));
        return response;
      })
      .catch(() => caches.match(event.request))
  );
});
