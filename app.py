        async function checkSharedPdf() {
            const params = new URLSearchParams(window.location.search);
            const sharedMode = params.get("shared") === "1" ? "sw" : (params.get("server_shared") === "1" ? "server" : null);
            if (!sharedMode) return;

            window.history.replaceState({}, document.title, "/");
            let blob = null;
            let rawName = "Shared_Notes.pdf";

            if (sharedMode === "sw") {
                const cache = await caches.open("shared-pdfs");
                const resp = await cache.match("/shared-latest.pdf");
                if (!resp) return;
                rawName = decodeURIComponent(resp.headers.get("X-Filename") || rawName);
                blob = await resp.blob();
                await cache.delete("/shared-latest.pdf");
            } else {
                const resp = await fetch("/get_shared_pdf");
                if (!resp.ok) return;
                rawName = resp.headers.get("X-Filename") || rawName;
                blob = await resp.blob();
            }

            const sharedFile = new File([blob], rawName, { type: "application/pdf" });
            const dt = new DataTransfer();
            dt.items.add(sharedFile);
            document.getElementById("pdfInput").files = dt.files;

            let tries = 0;
            while (!window.pdfjsLib && tries < 15) {
                await new Promise(r => setTimeout(r, 250));
                tries++;
            }
            uploadPDF();
        }
