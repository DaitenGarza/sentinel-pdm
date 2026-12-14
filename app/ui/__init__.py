"""Design system of the dashboard: tokens, stylesheet, motion runtime and HTML components.

``tokens``      every colour, space, radius, duration and easing curve, in one place
``styles.css``  the stylesheet; it reads tokens only through CSS custom properties
``motion.js``   number roll, text swap, tilt and completion effects (no framework, no iframe)
``components``  HTML building blocks (hero, KPI tiles, badges, panels, skeletons)

Pages normally reach this package through ``common`` (``C.ui``).
"""
