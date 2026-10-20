# Legacy intrusion-monitor source

This experimental implementation is retained for attribution and code review.
The public `monitor.py` entry point is disabled; importing it or requesting help
does not open a camera, initialize a database, read configuration or send alerts.
The former implementation is isolated inside a private, uninvoked function.
Its presence is not a supported live-monitoring feature.

Use the [independent local-file demo](../README.md) for supported image/video
box detection. No camera, Telegram or production database integration is provided.
[config.example.py](config.example.py) was written from safe source interfaces
and contains only empty accounts and relative placeholder paths. It is not an
operational setup recipe. No real configuration is included or required.

The separate event viewer supports explicit user-supplied databases in read-only
mode; importing/help does not open a database. Nothing is bundled to inspect:

```bash
python intrusion_monitor/view_events.py --help
python intrusion_monitor/view_events.py --db /absolute/path/to/your-events.db
```

Live streams, notification behavior and full recording lifecycle require a
separate implementation and review before enabling them. Person detections do
not establish intent. See [credits](../CREDITS.md) and
[third-party notices](../THIRD_PARTY_NOTICES.md) for attribution/license status.
