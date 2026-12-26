#!/usr/bin/env bash
# Run from the release workflow, after testing dist/frametag.
set -euo pipefail

repo="repos/$GITHUB_REPOSITORY"
tag=$(gh release list --exclude-drafts --exclude-pre-releases --limit 1 --json tagName --jq '.[0].tagName // empty')
if [[ -z "$tag" ]]; then
    gh release create latest --target "$GITHUB_SHA" --title FrameTag --notes ""
    tag=latest
fi

# Keep the current download intact until GitHub has the entire new file.
ln -f dist/frametag dist/frametag.next
gh release upload "$tag" dist/frametag.next --clobber
release=$(gh api "$repo/releases/tags/$tag")
id=$(jq -er '.id' <<< "$release")
size=$(stat -f %z dist/frametag)
next=$(jq -er --argjson size "$size" '.assets[] | select(
    .name == "frametag.next" and .state == "uploaded" and .size == $size) | .id' <<< "$release")
old=$(jq -r '.assets[] | select(.name == "frametag") | .id' <<< "$release")

assets="$repo/releases/assets"
head=$(gh api "$repo/git/ref/heads/main" --jq '.object.sha')
if [[ "$head" != "$GITHUB_SHA" ]]; then
    echo "A newer commit is on main. Skipping publication."
    gh api --method DELETE "$assets/$next"
    exit 0
fi

# Keep the existing release and model archives when moving to the rolling tag.
git push --force origin "$GITHUB_SHA:refs/tags/latest"
if [[ "$tag" != latest ]]; then
    gh api --silent --method PATCH "$repo/releases/$id" -f tag_name=latest -f name=FrameTag -f make_latest=true
fi

rename_asset() {
    gh api --silent --method PATCH "$assets/$1" -f name="$2"
}

if [[ -n "$old" ]]; then
    rename_asset "$old" "frametag.previous-$old"
fi
if ! rename_asset "$next" frametag; then
    if [[ -n "$old" ]]; then rename_asset "$old" frametag; fi
    exit 1
fi
if [[ -n "$old" ]]; then
    gh api --method DELETE "$assets/$old"
fi
