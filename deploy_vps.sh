#!/usr/bin/env bash
set -euo pipefail

DOMAIN="${1:-cctv.becsys.online}"
APP_DIR="/opt/cctv"
REPO_URL="https://github.com/rahul-jamana/cctv-attendance.git"

echo "==> [1/5] Installing Ubuntu dependencies..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y git python3-venv python3-dev build-essential libgl1 libglib2.0-0 nginx certbot python3-certbot-nginx

echo "==> [2/5] Cloning or updating $APP_DIR..."
if [ -d "$APP_DIR/.git" ]; then
  git -C "$APP_DIR" pull --ff-only
else
  git clone "$REPO_URL" "$APP_DIR"
fi

echo "==> [3/5] Setting up Python virtualenv and packages..."
cd "$APP_DIR"
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

echo "==> [4/5] Configuring systemd service (cctv.service)..."
cat <<EOF > /etc/systemd/system/cctv.service
[Unit]
Description=CCTV Face Attendance FastAPI
After=network.target

[Service]
User=root
WorkingDirectory=$APP_DIR
ExecStart=$APP_DIR/.venv/bin/uvicorn web_app:app --host 127.0.0.1 --port 8000 --workers 1
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now cctv
systemctl restart cctv

echo "==> [5/5] Configuring Nginx for $DOMAIN..."
cat <<EOF > "/etc/nginx/sites-available/$DOMAIN"
server {
    listen 80;
    server_name $DOMAIN;
    client_max_body_size 20M;

    location / {
        proxy_pass http://127.0.0.1:8000;
        proxy_http_version 1.1;
        proxy_set_header Host \$host;
        proxy_set_header X-Real-IP \$remote_addr;
        proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto \$scheme;
        proxy_buffering off;
        proxy_read_timeout 3600s;
    }
}
EOF

ln -sf "/etc/nginx/sites-available/$DOMAIN" "/etc/nginx/sites-enabled/$DOMAIN"
rm -f /etc/nginx/sites-enabled/default
nginx -t && systemctl reload nginx

if command -v ufw >/dev/null 2>&1 && ufw status | grep -q "Status: active"; then
  ufw allow 'Nginx Full' || true
fi

echo ""
echo "App is running locally on the VPS (http://127.0.0.1:8000)."
echo "Attempting free HTTPS certificate for $DOMAIN..."
if certbot --nginx -d "$DOMAIN" --non-interactive --agree-tos --register-unsafely-without-email --redirect; then
  echo ""
  echo "SUCCESS! Live at: https://$DOMAIN"
else
  echo ""
  echo "HTTP is live, but SSL failed because $DOMAIN DNS does not point to this VPS IP yet."
  echo "Point the A record for '$DOMAIN' to $(curl -s https://api.ipify.org), then run:"
  echo "  certbot --nginx -d $DOMAIN"
fi
