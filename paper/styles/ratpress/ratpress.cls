% ratpress: a clean, modern class for scientific papers.
%
% Built on KOMA-Script's scrartcl. Every visual choice is a variable set in ratpress-settings.tex.
% The look follows akhmadejev.github.io: a Georgia-style serif in regular weight for text and
% headings, Inter for labels, and a warm monochrome palette.
%
% Options:
%   digital  (default)  one-sided
%   print               two-sided with a binding offset, blank pages left empty

\NeedsTeXFormat{LaTeX2e}
\ProvidesClass{ratpress}[2026/11/30 v0.2 Clean, modern paper style]

% ============================================================================
% Options
% ============================================================================
\newif\ifrp@print
\DeclareOption{print}{\rp@printtrue}
\DeclareOption{digital}{\rp@printfalse}
\DeclareOption*{\ClassWarning{ratpress}{Unknown option `\CurrentOption' ignored}}
\ProcessOptions\relax

% ============================================================================
% Variables
% ============================================================================
% \rpset{name}{value} sets a variable, \rpget{name} reads it. Only the names defined below exist.
\newcommand*\rp@define[2]{\expandafter\def\csname rp@var@#1\endcsname{#2}}
\newcommand*\rpset[2]{%
  \@ifundefined{rp@var@#1}%
    {\ClassError{ratpress}{Unknown setting `#1'}{The available settings are listed in ratpress-settings.tex.}}%
    {\expandafter\def\csname rp@var@#1\endcsname{#2}}}
\newcommand*\rpget[1]{\csname rp@var@#1\endcsname}
% \rp@ifvar{name}{value}{if equal}{if not}
\newcommand\rp@ifvar[4]{%
  \edef\rp@tmpa{\rpget{#1}}\edef\rp@tmpb{#2}%
  \ifx\rp@tmpa\rp@tmpb #3\else #4\fi}

\rp@define{language}{british}
\rp@define{font}{gelasio}
\rp@define{labelfont}{inter}
\rp@define{bodysize}{10.5pt}
\rp@define{linespacing}{1.15}
\rp@define{titlesize}{24pt}
\rp@define{captionsize}{9pt}
\rp@define{tablesize}{9pt}
\rp@define{footnotesize}{8.5pt}
\rp@define{headersize}{7.5pt}
\rp@define{paper}{a4}
\rp@define{textwidth}{150mm}
\rp@define{textheight}{232mm}
\rp@define{bindingoffset}{6mm}
\rp@define{parskip}{0.6\baselineskip}
\rp@define{textcolor}{202020}
\rp@define{mutedcolor}{6B6A66}
\rp@define{rulecolor}{D3D0C9}
\rp@define{sectionstart}{newpage}
\rp@define{floats}{anchored}
\rp@define{floatgap}{0.25}
\rp@define{floatscope}{section}
\rp@define{theoremnumbering}{section}
\rp@define{equationnumbering}{document}
\rp@define{headerleft}{}
\rp@define{headercenter}{}
\rp@define{headerright}{}
\rp@define{linenumbers}{false}
\rp@define{bibstyle}{unsrtnat}

% A settings file next to the main document wins; otherwise the framework's own copy is used.
\InputIfFileExists{./ratpress-settings.tex}{}{%
  \InputIfFileExists{ratpress-settings.tex}{}%
    {\ClassWarningNoLine{ratpress}{No ratpress-settings.tex found, so the defaults are used}}}

% ============================================================================
% Base class and page
% ============================================================================
\RequirePackage{fix-cm}  % lets the base font exist at any size before the chosen typeface loads
\edef\rp@classoptions{%
  \ifrp@print twoside=true\else twoside=false\fi,%
  numbers=noendperiod,captions=tableheading,%
  cleardoublepage=empty,bibliography=totoc}
\expandafter\LoadClass\expandafter[\rp@classoptions]{scrartcl}
\edef\rp@tmpa{\noexpand\KOMAoptions{paper=\rpget{paper},fontsize=\rpget{bodysize},DIV=calc}}\rp@tmpa

\ifrp@print
  \areaset[\rpget{bindingoffset}]{\rpget{textwidth}}{\rpget{textheight}}
\else
  \areaset{\rpget{textwidth}}{\rpget{textheight}}
\fi

% ============================================================================
% Language and typefaces
% ============================================================================
\edef\rp@tmpa{\noexpand\RequirePackage[\rpget{language}]{babel}}\rp@tmpa
\RequirePackage[T1]{fontenc}
\RequirePackage{amsmath}
\RequirePackage{amsthm}

% Text and matching mathematics.
\rp@ifvar{font}{gelasio}{%
  \RequirePackage[lining]{gelasio}%
  \RequirePackage[gelasio]{newtxmath}%  GelasioMath
}{\rp@ifvar{font}{charter}{%
  \RequirePackage{XCharter}%
  \RequirePackage[xcharter]{newtxmath}%
}{\rp@ifvar{font}{pagella}{%
  \RequirePackage{tgpagella}%
  \RequirePackage{newpxmath}%
}{\rp@ifvar{font}{libertine}{%
  \RequirePackage{libertine}%
  \RequirePackage[libertine]{newtxmath}%
}{\rp@ifvar{font}{cm}{%
  \RequirePackage{lmodern}%
  \RequirePackage{amssymb}%
}{\ClassError{ratpress}{Unknown font `\rpget{font}'}{Use gelasio, charter, pagella, libertine, or cm.}}}}}}

% Labels: captions, theorem names, the header, and the author line.
% Inter also replaces the serif default, so the text font is kept and restored around it.
\let\rp@rmdefault\rmdefault
\rp@ifvar{labelfont}{inter}{%
  \RequirePackage[type1,scale=0.88]{inter}%
}{\rp@ifvar{labelfont}{heros}{%
  \RequirePackage[scale=0.9]{tgheros}%
}{\ClassError{ratpress}{Unknown labelfont `\rpget{labelfont}'}{Use inter or heros.}}}
\newcommand*\rp@labelfamily{\sffamily}
\let\rmdefault\rp@rmdefault
\renewcommand*\familydefault{\rmdefault}
\renewcommand*\ttdefault{lmtt}

\RequirePackage[final,protrusion=true,expansion=true,letterspace=80]{microtype}
\linespread{\rpget{linespacing}}

% A font size from a variable, with a matching line spacing.
\newcommand*\rp@sizefont[1]{\fontsize{\rpget{#1}}{\dimexpr\rpget{#1}*6/5\relax}\selectfont}

% Small uppercase label text with open letter spacing, as in the website's kickers.
\newcommand*\rp@kickertext[1]{{\rp@labelfamily\fontsize{7.5pt}{9pt}\selectfont\color{rpmuted}\textls{\MakeUppercase{#1}}}}

% ============================================================================
% Colour: monochrome
% ============================================================================
\RequirePackage{xcolor}
\edef\rp@tmpa{\noexpand\definecolor{rptext}{HTML}{\rpget{textcolor}}}\rp@tmpa
\edef\rp@tmpa{\noexpand\definecolor{rpmuted}{HTML}{\rpget{mutedcolor}}}\rp@tmpa
\edef\rp@tmpa{\noexpand\definecolor{rprule}{HTML}{\rpget{rulecolor}}}\rp@tmpa
\AtBeginDocument{\color{rptext}}

% ============================================================================
% Paragraphs: a space between paragraphs and no indent; no widows, orphans, or lines in the margin
% ============================================================================
% The space between paragraphs is given a little flexibility so LaTeX can rank page breaks;
% with ragged-bottom pages it does not actually stretch on the page.
\setparsizes{0pt}{\rpget{parskip} plus 0.3\baselineskip}{0pt plus 1fil}
\clubpenalty=10000
\widowpenalty=10000
\displaywidowpenalty=10000
% When a paragraph cannot otherwise be broken, accept a looser line rather than one running into the margin.
\setlength{\emergencystretch}{3em}
\tolerance=1000
\raggedbottom
% Sections normally carry a bonus for starting a new page; with ragged-bottom pages that bonus
% sends sections to a new page whenever it can, so it is removed and sections simply flow.
\@secpenalty=0

% ============================================================================
% Headings: serif in regular weight
% ============================================================================
\setkomafont{disposition}{\normalfont\rmfamily}
\setkomafont{section}{\Large}
\setkomafont{subsection}{\large}
\setkomafont{subsubsection}{\normalsize\itshape}
\renewcommand*{\sectionformat}{\thesection\autodot\enskip}
\renewcommand*{\subsectionformat}{\thesubsection\autodot\enskip}
\renewcommand*{\subsubsectionformat}{\thesubsubsection\autodot\enskip}
\setkomafont{sectionentry}{\normalfont\rmfamily}

% Each section starts on a new page (a right-hand page in print), or simply flows.
\newcommand*\rp@sectionstart[1]{\ifrp@print\cleardoublepage\else\clearpage\fi}
\rp@ifvar{sectionstart}{newpage}{%
  \AddtoDoHook{heading/preinit/section}{\rp@sectionstart}%
}{\rp@ifvar{sectionstart}{flow}{}{%
  \ClassError{ratpress}{Unknown sectionstart setting `\rpget{sectionstart}'}{Use newpage or flow.}}}
\setkomafont{minisec}{\rp@labelfamily\bfseries\small}

% ============================================================================
% Running header and footer
% ============================================================================
\RequirePackage{scrlayer-scrpage}
\clearpairofpagestyles
% The three slots stay in the same place on every page, also in two-sided print.
\lohead{\rpget{headerleft}}\lehead{\rpget{headerleft}}
\cohead{\rpget{headercenter}}\cehead{\rpget{headercenter}}
\rohead{\rpget{headerright}}\rehead{\rpget{headerright}}
\cfoot*{\pagemark}
\setkomafont{pageheadfoot}{\normalfont\rp@labelfamily\rp@sizefont{headersize}\color{rpmuted}}
\setkomafont{pagenumber}{\normalfont\rp@labelfamily\rp@sizefont{headersize}\color{rpmuted}}
\setkomafont{headsepline}{\color{rprule}}
% A rule under the header whenever any slot has text.
\newif\ifrp@header
\@for\rp@slot:={headerleft,headercenter,headerright}\do{%
  \expandafter\ifx\csname rp@var@\rp@slot\endcsname\@empty\else\global\rp@headertrue\fi}
\ifrp@header\KOMAoptions{headsepline=0.4pt}\fi
\pagestyle{scrheadings}

% ============================================================================
% Footnotes
% ============================================================================
\setkomafont{footnote}{\rp@sizefont{footnotesize}}

% ============================================================================
% Figures, tables, and captions
% ============================================================================
\RequirePackage{graphicx}
\RequirePackage{booktabs}
\RequirePackage{float}
\RequirePackage{placeins}

% Captions: the label in the label font, then the caption text, in the caption size.
\setkomafont{caption}{\rp@sizefont{captionsize}}
\setkomafont{captionlabel}{\rp@labelfamily\bfseries}
\renewcommand*{\captionformat}{\enskip}
\setcapindent{0pt}
% The short bold first sentence of a caption.
\newcommand*\captiontitle[1]{\textbf{#1}}

% Tables in the table size, with rules in the rule colour.
\AddToHook{env/table/begin}{\rp@sizefont{tablesize}}

% Float placement, tuned so a float gets a page to itself only when it nearly fills it.
\setcounter{topnumber}{3}
\setcounter{bottomnumber}{2}
\setcounter{totalnumber}{4}
\renewcommand*{\topfraction}{0.9}
\renewcommand*{\bottomfraction}{0.8}
\renewcommand*{\textfraction}{0.07}
\renewcommand*{\floatpagefraction}{0.8}
\setlength{\floatsep}{12pt plus 4pt minus 2pt}
\setlength{\textfloatsep}{16pt plus 4pt minus 4pt}
\setlength{\intextsep}{14pt plus 4pt minus 4pt}
\setlength{\@fptop}{0pt}
\setlength{\@fpbot}{0pt plus 1fil}
\setlength{\@fpsep}{12pt plus 2pt}

% ----------------------------------------------------------------------------
% Anchored floats: a figure or table only ever appears between two paragraphs, so none
% interrupts a paragraph. Each is set aside where it is written and placed at the first
% paragraph break where it fits. If it is still waiting when the space left on the page is
% at most `floatgap' of the page, it starts the next page, so no more than that is left empty.
% ----------------------------------------------------------------------------
\newcount\rp@floatsmade
\newcount\rp@floatsplaced
\newif\ifrp@inanchored
\newif\ifrp@fits
\newif\ifrp@nearlyfull
\newif\ifrp@more
% The box holding float number #1.
\newcommand*\rp@fbox[1]{\csname rp@fbox@\number#1\endcsname}

% Typeset float body #2 of type #1 into the current float's box, as wide as the text.
\newcommand\rp@buildbox[2]{%
  \global\setbox\rp@fbox\rp@floatsmade\vbox{%
    \rp@inanchoredtrue
    \def\@captype{#1}%
    \hsize\textwidth \linewidth\textwidth \columnwidth\textwidth
    \@parboxrestore
    \normalsize\normalfont
    \def\rp@tmpa{table}\def\rp@tmpb{#1}%
    \ifx\rp@tmpa\rp@tmpb\rp@sizefont{tablesize}\fi
    #2\par}}

% Set a float aside. A full-page figure is typeset twice: once to measure its caption, and
% once with the figure as large as the page allows around that caption.
\newcommand\rp@anchoredfloat[2]{%
  \global\advance\rp@floatsmade\@ne
  \expandafter\ifx\csname rp@fbox@\number\rp@floatsmade\endcsname\relax
    \expandafter\newbox\csname rp@fbox@\number\rp@floatsmade\endcsname
  \fi
  \edef\rp@restorecounters{%
    \noexpand\setcounter{figure}{\the\c@figure}\noexpand\setcounter{table}{\the\c@table}}%
  \global\rp@fullpagefalse
  \global\rp@imagelimit\maxdimen
  \rp@buildbox{#1}{#2}%
  \ifrp@fullpage
    \rp@restorecounters
    \@tempdima\ht\rp@fbox\rp@floatsmade \advance\@tempdima\dp\rp@fbox\rp@floatsmade
    \advance\@tempdima-\rp@imageheight
    \global\rp@imagelimit\textheight
    \global\advance\rp@imagelimit-\@tempdima
    \global\advance\rp@imagelimit-6pt
    \rp@buildbox{#1}{#2}%
  \fi
  % Directly after a heading, place it now, so the heading moves to the next page with it
  % rather than being left alone at the bottom of a page.
  \if@nobreak\rp@placeall\else\rp@placeifbetweenparagraphs\fi}

% Measure the next waiting float against the space left on the page.
\newcommand\rp@measure{%
  \@tempcnta\rp@floatsplaced \advance\@tempcnta\@ne
  \@tempdima\ht\rp@fbox\@tempcnta \advance\@tempdima\dp\rp@fbox\@tempcnta
  \advance\@tempdima 2\intextsep
  \rp@nearlyfullfalse
  \ifdim\pagegoal=\maxdimen
    \rp@fitstrue  % nothing on the page yet
  \else
    \@tempdimb\pagegoal \advance\@tempdimb-\pagetotal
    \ifdim\@tempdima<\@tempdimb
      \rp@fitstrue
    \else
      \rp@fitsfalse
      \ifdim\@tempdimb<\rpget{floatgap}\textheight \rp@nearlyfulltrue\fi
    \fi
  \fi}

\newcommand\rp@placenext{%
  \global\advance\rp@floatsplaced\@ne
  \addvspace{\intextsep}%
  \box\rp@fbox\rp@floatsplaced
  \addvspace{\intextsep}}

% Place every waiting float that fits. When the page is nearly full, the next float is placed
% anyway: it does not fit, so the page simply ends before it and it starts the next page.
\newcommand\rp@placewaiting{%
  \rp@moretrue
  \loop
    \ifnum\rp@floatsplaced<\rp@floatsmade\else\rp@morefalse\fi
  \ifrp@more
    \rp@measure
    \ifrp@fits
      \rp@placenext
    \else
      \ifrp@nearlyfull\rp@placenext\else\rp@morefalse\fi
    \fi
  \repeat}

% Place every waiting float now; any that does not fit starts the next page.
\newcommand\rp@placeall{%
  \loop\ifnum\rp@floatsplaced<\rp@floatsmade
    \rp@placenext
  \repeat}

% Only in the main text, between paragraphs: not inside a float, a box, a list, or a heading,
% which LaTeX typesets as a short paragraph of its own.
\newif\ifrp@inheading
\newcommand*\rp@headingstarts[1]{\rp@inheadingtrue}
\AddtoDoHook{heading/begingroup/section}{\rp@headingstarts}
\AddtoDoHook{heading/begingroup/subsection}{\rp@headingstarts}
\AddtoDoHook{heading/begingroup/subsubsection}{\rp@headingstarts}
\AddtoDoHook{heading/begingroup/paragraph}{\rp@headingstarts}
\AddtoDoHook{heading/begingroup/subparagraph}{\rp@headingstarts}
\newcommand\rp@placeifbetweenparagraphs{%
  \ifrp@inanchored\else\ifrp@inheading\else\ifvmode\ifinner\else\ifnum\@listdepth=\z@
    \rp@placewaiting
  \fi\fi\fi\fi\fi}

% ----------------------------------------------------------------------------
% Full-page figures: \rpfullpage{file} gives the figure that includes that file a page of its
% own, scaled to the full text width or to the full height left by its caption.
% ----------------------------------------------------------------------------
\newif\ifrp@fullpage
\newdimen\rp@imagelimit
\newdimen\rp@imageheight
\newdimen\rp@imagemax
\newcommand*\rpfullpage[1]{\expandafter\gdef\csname rp@fullpage@\detokenize{#1}\endcsname{}}
\NewCommandCopy\rp@includegraphics\includegraphics
\RenewDocumentCommand\includegraphics{s O{} m}{%
  \ifcsname rp@fullpage@\detokenize{#3}\endcsname
    \global\rp@fullpagetrue
    \ifdim\rp@imagelimit=\maxdimen\rp@imagemax\textheight\else\rp@imagemax\rp@imagelimit\fi
    \setbox\@tempboxa\hbox{\rp@includegraphics[#2,width=\textwidth,height=\rp@imagemax,keepaspectratio]{#3}}%
    \global\rp@imageheight\ht\@tempboxa
    \box\@tempboxa
  \else
    \IfBooleanTF{#1}{\rp@includegraphics*[#2]{#3}}{\rp@includegraphics[#2]{#3}}%
  \fi}

% Keep every figure and table within its own part of the text: waiting floats are placed
% before the next heading at the `floatscope' level or above.
\newcommand*\rp@floatbarrier[1]{\par\rp@placeall}
\newcommand*\rp@scopebarriers{%
  \AddtoDoHook{heading/preinit/section}{\rp@floatbarrier}%
  \rp@ifvar{floatscope}{section}{}{%
    \AddtoDoHook{heading/preinit/subsection}{\rp@floatbarrier}%
    \rp@ifvar{floatscope}{subsection}{}{%
      \rp@ifvar{floatscope}{subsubsection}{%
        \AddtoDoHook{heading/preinit/subsubsection}{\rp@floatbarrier}%
      }{\ClassError{ratpress}{Unknown floatscope setting `\rpget{floatscope}'}%
        {Use section, subsection, or subsubsection.}}}}}

\rp@ifvar{floats}{anchored}{%
  \rp@scopebarriers
  \RenewDocumentEnvironment{figure}{o +b}{\rp@anchoredfloat{figure}{#2}}{}%
  \RenewDocumentEnvironment{table}{o +b}{\rp@anchoredfloat{table}{#2}}{}%
  \AddToHook{para/after}{\rp@placeifbetweenparagraphs}%
  \AddToHook{cmd/clearpage/before}{\rp@placeall}%
  \renewcommand*\FloatBarrier{\par\rp@placeall}%
}{\rp@ifvar{floats}{natural}{}{%
  \ClassError{ratpress}{Unknown floats setting `\rpget{floats}'}{Use anchored or natural.}}}

% ============================================================================
% Mathematics
% ============================================================================
\RequirePackage{mathtools}
\RequirePackage{bm}
\rp@ifvar{equationnumbering}{section}{\numberwithin{equation}{section}}{}

% Statements: theorem, lemma, proposition, corollary, conjecture (italic body).
\newtheoremstyle{rpstatement}{0.6\baselineskip}{0.6\baselineskip}{\itshape}{0pt}%
  {\rp@labelfamily\bfseries}{.}{0.5em}%
  {\thmname{#1}\thmnumber{ #2}\thmnote{\normalfont\rp@labelfamily\ (#3)}}
% Definitions: definition, assumption, ansatz, hypothesis, example (upright body).
\newtheoremstyle{rpdefinition}{0.6\baselineskip}{0.6\baselineskip}{\normalfont}{0pt}%
  {\rp@labelfamily\bfseries}{.}{0.5em}%
  {\thmname{#1}\thmnumber{ #2}\thmnote{\normalfont\rp@labelfamily\ (#3)}}
% Remarks: remark, note (upright body, lighter label).
\newtheoremstyle{rpremark}{0.5\baselineskip}{0.5\baselineskip}{\normalfont}{0pt}%
  {\rp@labelfamily}{.}{0.5em}%
  {\thmname{#1}\thmnumber{ #2}\thmnote{\ (#3)}}

% Each kind of statement has its own numbering, so Definition 1.1 and Ansatz 1.1 can both exist.
\newcommand*\rp@newstatement[2]{%
  \rp@ifvar{theoremnumbering}{section}{\newtheorem{#1}{#2}[section]}{\newtheorem{#1}{#2}}}
\theoremstyle{rpstatement}
\rp@newstatement{theorem}{Theorem}
\rp@newstatement{lemma}{Lemma}
\rp@newstatement{proposition}{Proposition}
\rp@newstatement{corollary}{Corollary}
\rp@newstatement{conjecture}{Conjecture}
\theoremstyle{rpdefinition}
\rp@newstatement{definition}{Definition}
\rp@newstatement{assumption}{Assumption}
\rp@newstatement{ansatz}{Ansatz}
\rp@newstatement{hypothesis}{Hypothesis}
\rp@newstatement{example}{Example}
\theoremstyle{rpremark}
\rp@newstatement{remark}{Remark}
\rp@newstatement{note}{Note}

% Proofs: the label in the label font and a small filled square at the end.
\renewcommand*{\qedsymbol}{\rule{0.42em}{0.42em}}
\renewenvironment{proof}[1][\proofname]{%
  \par\pushQED{\qed}\normalfont\topsep 0.4\baselineskip\relax
  \trivlist\item[\hskip\labelsep{\rp@labelfamily\bfseries#1.}]\ignorespaces
}{\popQED\endtrivlist\@endpefalse}

% ============================================================================
% Lists
% ============================================================================
\RequirePackage{enumitem}
\setlist{itemsep=0.2em, topsep=0.3em}

% ============================================================================
% Title, abstract, keywords, and licence
% ============================================================================
\newcommand*\rp@kicker{}
\newcommand*\rp@affiliation{}
\newcommand*\rp@correspondence{}
\newcommand*\rp@latestversion{}
\newcommand*\rp@keywords{}
\newcommand*\rp@licence{}
\newcommand\kicker[1]{\gdef\rp@kicker{#1}}
\newcommand\affiliation[1]{\gdef\rp@affiliation{#1}}
\newcommand\correspondence[1]{\gdef\rp@correspondence{#1}}
\newcommand\latestversion[1]{\gdef\rp@latestversion{#1}}
\newcommand\keywords[1]{\gdef\rp@keywords{#1}}
\newcommand\licence[1]{\gdef\rp@licence{#1}}

% The gaps on the first page have a comfortable natural size and may shrink to about half of it,
% so a long abstract and its keywords still fit on the first page without fixed tuning.
\newcommand\rp@frontskip[1]{\vskip #1 minus 0.6\dimexpr#1\relax}

% One labelled block under the title: a small grey label with its content indented below.
\newcommand\rp@titlefield[3]{%
  \ifx#3\@empty\else
    \rp@kickertext{#1}\par\nobreak\rp@frontskip{0.4em}%
    {\leftskip=1em\rp@labelfamily#2#3\par}\rp@frontskip{1.3em}%
  \fi}

\renewcommand*\maketitle{%
  \par
  \ifdefined\nolinenumbers\nolinenumbers\fi  % the title block is not part of the numbered text
  \begingroup
  \thispagestyle{plain.scrheadings}%
  \raggedright
  \ifx\rp@kicker\@empty\else\rp@kickertext{\rp@kicker}\par\vskip 1.2em\fi
  {\normalfont\rmfamily\fontsize{\rpget{titlesize}}{\dimexpr\rpget{titlesize}*23/20\relax}\selectfont
   \textls[-25]{\@title}\par}%
  \rp@frontskip{2.2em}%
  \setlength{\parskip}{0pt}%  the blocks set their own spacing
  \rp@titlefield{Authors}{\small}{\@author}%
  \rp@titlefield{Affiliation}{\footnotesize}{\rp@affiliation}%
  \rp@titlefield{Correspondence}{\footnotesize}{\rp@correspondence}%
  \rp@titlefield{Latest version}{\footnotesize}{\rp@latestversion}%
  \rp@frontskip{0.6em}%
  {\color{rprule}\rule{\linewidth}{0.4pt}}\par
  \rp@frontskip{1.6em}%
  \endgroup
  \rp@ifvar{linenumbers}{true}{\linenumbers}{}}

\renewenvironment{abstract}{%
  \par\noindent\rp@kickertext{\abstractname}\par
  \rp@frontskip{0.5em}\ignorespaces
}{%
  \par
  \ifx\rp@keywords\@empty\else
    \rp@frontskip{0.4em}\noindent\rp@kickertext{Keywords}\enskip{\small\rp@keywords}\par
  \fi
  \ifx\rp@licence\@empty\else
    \rp@frontskip{0.4em}\noindent\rp@kickertext{Licence}\enskip{\small\rp@licence}\par
  \fi
  \vskip 1em}

% ============================================================================
% References
% ============================================================================
\RequirePackage[numbers,square,sort&compress]{natbib}
\bibliographystyle{\rpget{bibstyle}}
\renewcommand*{\bibfont}{\small}
\setlength{\bibsep}{2pt plus 1pt}

% ============================================================================
% Line numbers
% ============================================================================
\rp@ifvar{linenumbers}{true}{%
  \ifrp@print\PassOptionsToPackage{switch}{lineno}\fi
  \RequirePackage{lineno}%
  \renewcommand*\linenumberfont{\normalfont\tiny\rp@labelfamily\color{rpmuted}}%
  \AtBeginDocument{\linenumbers}%
}{}

% ============================================================================
% Links and PDF outline: clickable, in the text colour
% ============================================================================
\RequirePackage{xurl}
\RequirePackage[colorlinks=true,allcolors=rptext]{hyperref}
\RequirePackage{bookmark}

\endinput
