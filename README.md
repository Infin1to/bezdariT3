# GO1 T3

## Сборка

```bash
docker buildx build --platform linux/amd64 --load -t go1-t3:v6 .
```

## Проверка

```bash
docker run --rm --network none go1-t3:v6 ping
```

## Запуск

```bash
cd ~/go1-simulator-public
python3 run_local.py --task T3 \
  --sim-image registry.cookcloud.ru/go1-hackathon-remote-stage/go1-sim:v1.0 \
  --participant-image go1-t3:v6 --headless --logs
```
