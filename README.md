# LamaLab website

Build with Hugo 0.128.0 extended using `hugo`. The theme, fonts, profiles and publication map render from this repository. For local editing use `hugo server`.

## People

Each profile lives in `content/team`. Move the same Markdown file to `content/alumni` when somebody leaves. For an existing profile, add its former address to the Hugo aliases list to preserve bookmarks. Profiles can include `period`, `project`, `project_url`, `project_description`, `next` and `next_url`. Publications are matched against the exact author name in the catalogue. Check spelling and accents when a paper is missing.

## News

News starts in September 2026. The homepage shows the latest three months with news. The full archive is at /news/. Dates must include a month. The site groups entries by month and uses the day only to sort them. Add a public arrival with `news_date` (quoted ISO date or month) and `news_text` (the words after the name) to the profile. For an internship or other announcement, add a dated entry to `data/news.json` with public Markdown in `text`. For papers, supply `doi` to check authors and override the automated wording.

The existing weekly refresh proposes changes to the publications catalogue and to `data/highlights.json` in the same pull request. Automated paper announcements require an exact catalogue match, more than one author, a date and an explicit upstream highlight. For awards and scholarships, confirm the announcement is public before adding the exact date, title and public wording to `publications/award-copy.json`. The sync only includes these selected awards. Include the public link in the wording. The date and title must both match, so an award in another year needs its own entry. A highlight or a link alone cannot add an award to the site. An explicit `highlight: false` suppresses a record. Records with a specified status must be published. Future items are skipped. Check dates, text and member permission before merging. Changes to private notes, amounts or contact information do not belong on the website.

## Data & tools

Edit `data/resources.json` to add or update a resource. Each entry has a category, name, description, main URL and optional logo and links. Add new categories to `layouts/shortcodes/resources.html`. The directory works without JavaScript. Category filters run entirely in the browser.

## Publications

For the four examples in Research, edit `data/examples.json`. The examples link to the current catalogue entry. A missing or single-author entry falls back to the full publications list. All papers remain available on Publications.

To test after installing `publications/requirements.txt`, run `python -m unittest discover -s publications`. To regenerate the news data using a local copy of the outputs repository, run `python publications/news.py /path/to/outputs/outputs`. Keep that private checkout outside the published files.

Short titles for the publication map live in `data/maplabels.json` under lowercase DOIs. New papers use their full title until a short title is added. Use comma-separated area names in braces in `publications/dois.txt` to preserve an assignment in the weekly catalogue refresh.
The figure uses `data/mapselection.json` for the questions, selected coauthored papers and ordering of group members. Its lines come from the research areas and author lists in the catalogue. When a profile uses a nickname add a `publication_name` to match the author byline. The people list sets the order only. A single matching byline is enough. If none of the selected papers covers a contributor, their most recent matching paper appears until a question is added. Check names and add a question in the weekly review. Kevin’s solo papers stay out of the examples. The index by year and the filters use the full catalogue.

Use **Community** for field-wide roadmaps, workshop reports, mentoring, education and broad perspectives. For research articles, choose the area that describes what the paper contributes. For instance, an analysis of whether predictions change with the training sample belongs under Evaluation. Reserve Action for decisions someone can take in the lab.

The weekly import reads each publication’s `media` list. Give each item a public `label` and `url`. Use `kind: news` for coverage. Other links, including preprints, books and author posts, appear under Related. Add supplementary links or corrections in `publications/links.json`, keyed by lowercase DOI. These take precedence over imported links with the same URL or label. Check the proposed links before merging the weekly update.

The corral mark comes from [the project homepage](https://lamalab-org.github.io/corral/corral_logo.png) and the PolyCARP icon from [the prediction app](https://polycarp.cheminfo.org/apple-touch-icon.png).
