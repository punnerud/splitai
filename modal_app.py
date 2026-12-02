"""Optional: run the SplitAI API on Modal, to measure the split over a real
network instead of localhost.

    pip install modal
    modal serve modal_app.py          # temporary URL, gone when you stop it
    node tests/e2e_fhe.mjs https://<the-url-modal-prints>/

Only the API is served (no static files); the database is a throwaway sqlite
file inside the container. There is no authentication — do not leave it up.
"""
import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("Django==5.1.15", "numpy==2.4.6", "django-extensions==4.1")
    .add_local_dir("core", "/root/app/core", ignore=["__pycache__"])
    .add_local_dir("splitai", "/root/app/splitai", ignore=["__pycache__"])
    .add_local_file("manage.py", "/root/app/manage.py")
    .add_local_file("index.html", "/root/app/index.html")
)

app = modal.App("splitai-fhe", image=image)


# 2 cores, one container (the sqlite file lives in it), short idle window.
@app.function(cpu=2, memory=1024, max_containers=1, scaledown_window=120)
@modal.concurrent(max_inputs=8)
@modal.wsgi_app()
def api():
    import os
    import sys

    sys.path.insert(0, "/root/app")
    os.chdir("/root/app")
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", "splitai.settings")

    import django
    from django.core.management import call_command
    from django.core.wsgi import get_wsgi_application

    django.setup()
    call_command("migrate", interactive=False, verbosity=0)
    return get_wsgi_application()
