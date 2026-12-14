const paths = {
  panel: "M4 3.5h16a1 1 0 0 1 1 1v15a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1v-15a1 1 0 0 1 1-1 M9 4v16",
  new: "M5 12h14M12 5v14",
  search: "M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 1 1 15 0ZM16 16l5 5",
  chat: "M20.8 11.5A8.8 8.8 0 0 1 8 19.6L3 21l1.35-5A8.8 8.8 0 1 1 20.8 11.5Z",
  info: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM9.4 9a2.65 2.65 0 1 1 4 2.3c-1.1.7-1.4 1.05-1.4 2.2M12 17h.01",
  user: "M16 8a4 4 0 1 1-8 0 4 4 0 0 1 8 0ZM4.5 20a7.6 6 0 0 1 15 0",
  folder:
    "M2.5 6a2 2 0 0 1 2-2H10l2.4 2.5h7.1a2 2 0 0 1 2 2V18a2 2 0 0 1-2 2h-15a2 2 0 0 1-2-2ZM3 10h18",
  layers: "M2 7.5 12 2.5l10 5-10 5ZM2 12l10 5 10-5M2 16.5l10 5 10-5",
  case: "M5 6.5h14a2 2 0 0 1 2 2V18a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V8.5a2 2 0 0 1 2-2ZM8.5 6V4.5A1.5 1.5 0 0 1 10 3h4a1.5 1.5 0 0 1 1.5 1.5V6M3 11q9 4 18 0M12 12v3",
  launch: "M6 18 18 6H7M18 6v11",
  send: "M12 20V4M5 11l7-7 7 7",
  stop: "M6 6H18V18H6Z",
  close: "M6 6l12 12M6 18 18 6",
  retry: "M4 11a8 8 0 1 1 1.7 6M4 5v6h6",
  bolt: "m14 2-11 12h8l-1 8 11-13h-8Z",
  file: "M5 2.5h9l5 5v14H5ZM14 3v5h5M9 12h6M9 16h4",
  lock: "M5 10h14v11H5ZM8 10V7a4 4 0 1 1 8 0v3M12 14v3",
  time: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0ZM12 7v5l3 2",
  copy: "M9 9h12v12H9ZM15 5V3H3v12h2",
  check: "M4 12l5 5L20 6",
};
export function Icon({ name, size = 18 }: { name: keyof typeof paths; size?: number }) {
  return (
    <svg
      aria-hidden="true"
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill={name === "stop" ? "currentColor" : "none"}
      stroke="currentColor"
      strokeWidth="1.8"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <path d={paths[name]} />
    </svg>
  );
}

export function Logo() {
  return (
    <svg aria-hidden="true" viewBox="0 0 36 36" width="33" height="33">
      <rect width="36" height="36" rx="11" fill="#6259ef" />
      <path d="M8 13.5 18 8l10 5.5L18 19Z" fill="white" />
      <path
        d="m8 18 10 5.5L28 18M8 23l10 5.5L28 23"
        stroke="#eceaff"
        strokeWidth="2.2"
        strokeLinecap="round"
        strokeLinejoin="round"
        fill="none"
      />
    </svg>
  );
}

export function Mascot() {
  return (
    <svg className="mascot" viewBox="0 0 280 158" aria-hidden="true">
      <defs>
        <radialGradient id="shell" cx=".38" cy=".23" r=".79">
          <stop stopColor="#fff" />
          <stop offset=".55" stopColor="#fafaff" />
          <stop offset=".84" stopColor="#dee2fc" />
          <stop offset="1" stopColor="#aba5eb" />
        </radialGradient>
        <linearGradient id="visor" x2=".42" y2="1">
          <stop stopColor="#51528b" />
          <stop offset=".52" stopColor="#1b2052" />
          <stop offset="1" stopColor="#2f3270" />
        </linearGradient>
        <linearGradient id="ear" x2=".3" y2="1">
          <stop stopColor="#bdbafe" />
          <stop offset=".45" stopColor="#877cff" />
          <stop offset="1" stopColor="#5240cb" />
        </linearGradient>
        <radialGradient id="glow">
          <stop stopColor="#9998f5" stopOpacity=".5" />
          <stop offset="1" stopColor="#adb0ff" stopOpacity="0" />
        </radialGradient>
        <path id="star" d="M0-12Q1-1 10 0 1 1 0 12-1 1-10 0-1-1 0-12" />
      </defs>
      <ellipse cx="140" cy="143" rx="48" ry="6" fill="url(#glow)" />
      <g transform="rotate(-8 140 80)">
        <ellipse cx="140" cy="86" rx="109" ry="28" fill="none" stroke="#d7d6ff" strokeWidth="1.3" />
        <circle cx="36" cy="78" r="4" fill="#b4aaff" />
        <circle cx="225" cy="103.5" r="3" fill="#9897ff" />
      </g>
      <g transform="rotate(-7 140 76)">
        <path d="M140 40V18" stroke="#8175ed" strokeWidth="4" />
        <circle cx="140" cy="17" r="7" fill="url(#ear)" />
        <circle cx="138" cy="14" r="2.3" fill="white" opacity=".7" />
        <path d="M114 97Q115 130 139 133T167 97" fill="url(#shell)" stroke="#c6c8ff" />
        <ellipse cx="139" cy="116" rx="6" ry="3.4" fill="#9585ff" />
        <ellipse
          cx="101"
          cy="111"
          rx="8"
          ry="15"
          transform="rotate(38 101 111)"
          fill="url(#shell)"
          stroke="#c6c8ff"
        />
        <ellipse
          cx="182"
          cy="107"
          rx="8"
          ry="15"
          transform="rotate(48 182 107)"
          fill="url(#shell)"
          stroke="#c6c8ff"
        />
        <rect x="77" y="54" width="126" height="34" rx="15" fill="url(#ear)" />
        <rect x="86" y="30" width="108" height="77" rx="35" fill="url(#shell)" stroke="#cccafa" />
        <rect
          x="96"
          y="44"
          width="86"
          height="53"
          rx="25"
          fill="url(#visor)"
          stroke="#c7cafa"
          strokeWidth="3"
        />
        <path
          d="M105 61Q116 46 147 50"
          stroke="white"
          opacity=".16"
          strokeWidth="4"
          strokeLinecap="round"
          fill="none"
        />
        {[120, 158].map((x) => (
          <g key={x}>
            <rect x={x - 5} y="60" width="10" height="19" rx="5" fill="#4e98ff" />
            <rect x={x - 3.5} y="61" width="7" height="16" rx="4" fill="#8cf6ff" />
          </g>
        ))}
        <path
          d="M133 78q6 7 12 0"
          stroke="#a1ecff"
          strokeWidth="3"
          strokeLinecap="round"
          fill="none"
        />
      </g>
      <use href="#star" x="61" y="49" fill="#9281ff" />
      <use href="#star" x="216" y="25" fill="#7465f7" />
      <use href="#star" transform="translate(237 39) scale(.5)" fill="#ac9afe" />
      <use href="#star" transform="translate(76 113) scale(.65)" fill="#84baff" />
    </svg>
  );
}
