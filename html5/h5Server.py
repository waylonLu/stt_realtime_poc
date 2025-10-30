# -*- coding: utf-8 -*-
###
### Copyright FunASR (https://github.com/alibaba-damo-academy/FunASR). All Rights
### Reserved. MIT License  (https://opensource.org/licenses/MIT)
###
### 2022-2023 by zhaoming,mali aihealthx.com


from flask import Flask, render_template, request, send_from_directory, jsonify, redirect, url_for

# from gevent.pywsgi import WSGIServer

import datetime
import random
import string
import time
import os
from dotenv import load_dotenv

load_dotenv()


app = Flask(__name__, static_folder="static", static_url_path="/static")

@app.route("/")
def homePage():
    return redirect("/static/index.html")

# Environment variables with defaults
host = os.environ.get("HTML_HOST", "0.0.0.0")
port = int(os.environ.get("HTML_PORT", "1337"))
certfile = os.environ.get("HTML_CERTFILE")
keyfile = os.environ.get("HTML_KEYFILE")

if __name__ == "__main__":
    # WSGIServer
    # ssl = {
    #    'certfile': 'server.crt',
    #    'keyfile': 'server.key'
    # }
    # httpsServer = WSGIServer(("0.0.0.0",port), app, **ssl)
    # httpsServer.serve_forever()

    # flask
    print("srv run on ", port)

    app.run(
        debug=False,
        threaded=True,
        host=host,
        port=port,
        ssl_context=(certfile, keyfile) if certfile and keyfile else None,
    )
