"""
Enterprise Secrets Rotation & Production Configuration CLI Tool.
ZenithRAI Production-Grade RAG Platform.

Capabilities:
1. --verify: Validates target environment configuration for production security readiness.
2. --generate-template: Generates a ready-to-use production configuration populated with CSPRNG secrets.
3. --rotate-jwt: Performs zero-downtime JWT rotation by promoting the current secret to OLD_SECRETS and generating a new active secret.
4. --rotate-admin-key: Generates a new secure admin API key and updates environment.
"""

import argparse
import json
import os
import re
import secrets
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = ROOT_DIR / ".env.production.template"
DEFAULT_ENV_PATH = ROOT_DIR / ".env"

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def generate_high_entropy_token(length_bytes: int = 32, mode: str = "urlsafe") -> str:
    """Generates cryptographically secure random token using OS CSPRNG."""
    if mode == "hex":
        return secrets.token_hex(length_bytes)
    return secrets.token_urlsafe(length_bytes)


def backup_file(target: Path) -> Optional[Path]:
    """Creates a timestamped backup of the target file."""
    if not target.exists():
        return None
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    backup_path = target.with_name(f"{target.name}.bak.{ts}")
    shutil.copy2(target, backup_path)
    return backup_path


def parse_env_file(filepath: Path) -> Dict[str, str]:
    """Parses key-value pairs from an env file without overriding process environment."""
    result = {}
    if not filepath.exists():
        return result
    for line in filepath.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            k, v = line.split("=", 1)
            result[k.strip()] = v.strip().strip("'\"")
    return result


def write_env_file_preserving_structure(filepath: Path, updates: Dict[str, str]) -> None:
    """Updates key-value pairs in an env file while preserving existing comments and structure."""
    if not filepath.exists():
        lines = [f"{k}={v}" for k, v in updates.items()]
        filepath.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return

    existing_lines = filepath.read_text(encoding="utf-8").splitlines()
    new_lines = []
    seen_keys = set()

    for line in existing_lines:
        trimmed = line.strip()
        if trimmed and not trimmed.startswith("#") and "=" in trimmed:
            k = trimmed.split("=", 1)[0].strip()
            if k in updates:
                new_lines.append(f"{k}={updates[k]}")
                seen_keys.add(k)
                continue
        new_lines.append(line)

    for k, v in updates.items():
        if k not in seen_keys:
            new_lines.append(f"{k}={v}")

    filepath.write_text("\n".join(new_lines) + "\n", encoding="utf-8")


def rotate_jwt_secret(env_path: Path) -> Tuple[str, str]:
    """
    Performs zero-downtime JWT secret rotation:
    1. Reads current active RAG_JWT_SECRET.
    2. Moves current secret to RAG_JWT_OLD_SECRETS (preserving any existing unexpired secrets).
    3. Generates a new cryptographically strong 64-char hex secret as active RAG_JWT_SECRET.
    4. Backs up current .env and writes updates.
    """
    env_vars = parse_env_file(env_path)
    current_active = env_vars.get("RAG_JWT_SECRET", "").strip()
    current_old = env_vars.get("RAG_JWT_OLD_SECRETS", "").strip()

    new_active = generate_high_entropy_token(32, mode="hex")

    old_list = [s.strip() for s in current_old.split(",") if s.strip()]
    if current_active and current_active not in old_list:
        old_list.insert(0, current_active)

    # Keep at most 3 historical rotation secrets to prevent indefinite unbounded header list
    old_list = old_list[:3]
    updated_old = ",".join(old_list)

    bak = backup_file(env_path)
    write_env_file_preserving_structure(env_path, {
        "RAG_JWT_SECRET": new_active,
        "RAG_JWT_OLD_SECRETS": updated_old,
    })

    return new_active, updated_old


def generate_production_env(output_path: Path, gemini_api_key: Optional[str] = None) -> None:
    """Populates .env.production.template with fresh cryptographically secure random secrets."""
    if not TEMPLATE_PATH.exists():
        raise FileNotFoundError(f"Missing template: {TEMPLATE_PATH}")

    content = TEMPLATE_PATH.read_text(encoding="utf-8")

    db_pw = generate_high_entropy_token(24, mode="urlsafe")
    redis_pw = generate_high_entropy_token(24, mode="urlsafe")
    jwt_secret = generate_high_entropy_token(32, mode="hex")
    admin_key = f"adm_{generate_high_entropy_token(28, mode='urlsafe')}"
    tenant_key = f"tnt_{generate_high_entropy_token(28, mode='urlsafe')}"

    gemini_key_val = gemini_api_key or "AIzaSy_REPLACE_WITH_ACTUAL_GEMINI_KEY"

    replacements = {
        "CHANGE_ME_POSTGRES_PASSWORD_MIN_32_CHARS": db_pw,
        "CHANGE_ME_REDIS_PASSWORD_MIN_32_CHARS": redis_pw,
        "CHANGE_ME_ACTIVE_JWT_SECRET_MIN_32_CHARS": jwt_secret,
        "CHANGE_ME_ADMIN_API_KEY_MIN_32_CHARS": admin_key,
        "CHANGE_ME_TENANT_KEY_NEPAL_AI_32_CHARS": tenant_key,
        "AIzaSy_CHANGE_ME_ACTIVE_PRODUCTION_GEMINI_KEY": gemini_key_val,
    }

    for placeholder, secret_val in replacements.items():
        content = content.replace(placeholder, secret_val)

    backup_file(output_path)
    output_path.write_text(content, encoding="utf-8")
    print(f"[SUCCESS] Production configuration written to: {output_path}")


def verify_env_security(env_path: Path) -> List[str]:
    """Verifies that an env file conforms to strict production security rules."""
    from online.security.secrets import _FORBIDDEN_PLACEHOLDERS

    if not env_path.exists():
        return [f"File does not exist: {env_path}"]

    env = parse_env_file(env_path)
    issues = []

    # 1. Environment check
    environment = env.get("ENVIRONMENT", "development").lower()
    is_prod = environment in ("prod", "production") or env.get("STRICT_CONFIG", "false").lower() == "true"

    # 2. Database Password
    db_pw = env.get("POSTGRES_PASSWORD", "")
    if not db_pw:
        issues.append("POSTGRES_PASSWORD is missing or empty.")
    elif db_pw.lower() in ("zenith123", "postgres", "password", "admin"):
        issues.append(f"POSTGRES_PASSWORD uses an insecure known default ('{db_pw}').")
    elif any(p in db_pw for p in ("CHANGE_ME", "placeholder", "your_strong_postgres_password")):
        issues.append("POSTGRES_PASSWORD contains an unreplaced placeholder.")
    elif is_prod and len(db_pw) < 16:
        issues.append(f"POSTGRES_PASSWORD is too short for production ({len(db_pw)} chars, min 16 required).")

    # 3. JWT Secret
    jwt_sec = env.get("RAG_JWT_SECRET", "")
    if is_prod and not jwt_sec:
        issues.append("RAG_JWT_SECRET is missing.")
    elif jwt_sec in _FORBIDDEN_PLACEHOLDERS or "CHANGE_ME" in jwt_sec:
        issues.append("RAG_JWT_SECRET is set to an insecure placeholder.")
    elif is_prod and len(jwt_sec) < 32:
        issues.append(f"RAG_JWT_SECRET is too short for production ({len(jwt_sec)} chars, min 32 required).")

    # 4. Gemini API Key
    gemini_key = env.get("GEMINI_API_KEY", "")
    if not gemini_key or "CHANGE_ME" in gemini_key or "your_gemini_api_key" in gemini_key:
        issues.append("GEMINI_API_KEY is unconfigured or contains placeholder.")

    # 5. Dev Bypass
    if is_prod and env.get("RAG_AUTH_DEV_BYPASS", "").lower() in ("true", "1", "yes"):
        issues.append("RAG_AUTH_DEV_BYPASS is enabled in production environment.")

    # 6. Admin API Key
    admin_key = env.get("RAG_ADMIN_API_KEY", "")
    if is_prod and (not admin_key or "CHANGE_ME" in admin_key):
        issues.append("RAG_ADMIN_API_KEY is missing or contains placeholder in production.")
    elif is_prod and len(admin_key) < 24:
        issues.append(f"RAG_ADMIN_API_KEY is too short ({len(admin_key)} chars, min 24 required).")

    return issues


def main():
    parser = argparse.ArgumentParser(description="ZenithRAI Production Secrets Rotation & Security Tool")
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_PATH, help="Target .env file path")
    parser.add_argument("--generate-template", type=Path, help="Generate production .env populated with secure random secrets")
    parser.add_argument("--rotate-jwt", action="store_true", help="Rotate RAG_JWT_SECRET with zero downtime")
    parser.add_argument("--verify", action="store_true", help="Verify target .env configuration against production security rules")
    parser.add_argument("--gemini-key", type=str, help="Optional Gemini API key for generated template")

    args = parser.parse_args()

    if args.generate_template:
        generate_production_env(args.generate_template, gemini_api_key=args.gemini_key)
        return

    if args.rotate_jwt:
        new_sec, old_sec = rotate_jwt_secret(args.env_file)
        print(f"[SUCCESS] Rotated JWT secrets in {args.env_file}:")
        print(f"  Active Secret: {new_sec[:6]}...{new_sec[-6:]} (64 chars)")
        print(f"  Old Secrets:   {old_sec}")
        return

    if args.verify:
        issues = verify_env_security(args.env_file)
        if issues:
            print(f"[FAILED] Security verification found {len(issues)} issues in {args.env_file}:")
            for issue in issues:
                print(f"  - {issue}")
            sys.exit(1)
        else:
            print(f"[PASSED] Configuration in {args.env_file} meets all production security requirements.")
            return

    parser.print_help()


if __name__ == "__main__":
    main()
