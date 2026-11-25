import QtQuick
import QtQuick.Layouts
import QtMultimedia
import QtQuick.Controls.Basic
import "."

// Objects: what the object detector looks for. Common things are switches, custom words are typed in, and
// anything else can be taught by dragging a box around it on the picture ("visual prompts"). The picture is live;
// pressing on it freezes that exact frame for the drag, and Track / Cancel / Esc return to live. Every change
// rebuilds the detector in the background (seconds to a minute); detection keeps running meanwhile.
Item {
    id: page
    readonly property var vs: svc.vocabState
    readonly property var st: svc.state
    property bool expanded: false
    // drag-a-box state (normalised to the still)
    property real ax: 0
    property real ay: 0
    property real bx: 0
    property real by: 0
    property bool dragging: false
    property bool asking: false
    readonly property real minPx: 16
    // live vs frozen: the stage shows live video until the user presses on it (or clicks Pause)
    property bool frozen: false
    property bool autoFrozen: false      // frozen by the press itself: a plain click on nothing goes back to live
    property var pressHit: null          // the live detection under the press (click-to-track)
    readonly property bool showStill: frozen && st.hasStill === true
    readonly property bool running: backend.status === "running"

    function freeze(preferScene, auto) {
        svc.freezeStill(preferScene)
        frozen = true
        autoFrozen = auto
    }
    function goLive() {
        if (!frozen) return
        frozen = false
        autoFrozen = false
        svc.releaseStill()
    }

    function cap(s) { return !s ? "" : s.length <= 2 ? s.toUpperCase() : s.charAt(0).toUpperCase() + s.slice(1) }
    function cancelBox() { dragging = false; asking = false; nameField.text = ""; pressHit = null; goLive() }
    function ask(prefill) {
        asking = true
        nameField.text = prefill || ""
        nameField.forceActiveFocus()
        nameField.selectAll()
    }
    function track() {
        var n = nameField.text.trim()
        if (n === "") { nameField.forceActiveFocus(); return }
        svc.addVisualPrompt(n, Math.min(ax, bx), Math.min(ay, by), Math.max(ax, bx), Math.max(ay, by))
        cancelBox()
    }

    onVisibleChanged: {
        if (!visible) { cancelBox(); return }
        svc.resortVocab()
    }
    Shortcut { sequence: "Esc"; enabled: page.visible && (page.dragging || page.asking || page.frozen)
               onActivated: page.cancelBox() }

    component BellToggle: Rectangle {
        id: bt
        property bool on: false
        signal toggled(bool value)
        width: 26; height: 24; radius: 6
        color: bma.pressed ? Theme.pressed : (bma.containsMouse ? Theme.hover : "transparent")
        Icon { anchors.centerIn: parent; name: "bell"; size: 15; stroke: 1.8; color: bt.on ? Theme.accent : Theme.tertiary }
        Rectangle {          // "off" slash
            visible: !bt.on
            anchors.centerIn: parent
            width: 17; height: 1.6; radius: 1
            rotation: -45
            color: Theme.tertiary
        }
        MouseArea { id: bma; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                    onClicked: bt.toggled(!bt.on) }
    }
    // Per-entry detection confidence: click cycles Auto (the global setting) -> Loose -> Firm -> Strict.
    component ConfPill: Rectangle {
        id: cp
        property real conf: 0
        property string entryId: ""
        readonly property var steps: [0, 0.15, 0.35, 0.5]
        readonly property var names: ["Auto", "Loose", "Firm", "Strict"]
        readonly property int at: {
            var best = 0
            for (var i = 1; i < steps.length; i++)
                if (Math.abs(steps[i] - conf) < Math.abs(steps[best] - conf)) best = i
            return best
        }
        width: cpl.implicitWidth + 12; height: 20; radius: 6
        color: cpa.pressed ? Theme.pressed : (cpa.containsMouse ? Theme.hover : "transparent")
        border.width: 0.5
        border.color: Theme.separator
        Text { id: cpl; anchors.centerIn: parent; text: cp.names[cp.at]
               font.family: Theme.font; font.pixelSize: 11; color: cp.at > 0 ? Theme.accent : Theme.secondary }
        MouseArea { id: cpa; anchors.fill: parent; hoverEnabled: true; cursorShape: Qt.PointingHandCursor
                    onClicked: svc.setVocabConf(cp.entryId, cp.steps[(cp.at + 1) % cp.steps.length]) }
        ToolTip.visible: cpa.containsMouse
        ToolTip.delay: 600
        ToolTip.text: "How sure the detector must be: Loose finds more (and more mistakes), Strict fewer. Auto uses the global setting."
    }
    component SectionTitle: Item {
        property alias text: tl.text
        property alias note: nt.text
        width: parent ? parent.width : 290
        height: 20
        Text { id: tl; anchors.verticalCenter: parent.verticalCenter
               font.family: Theme.font; font.pixelSize: 13; font.weight: Font.DemiBold; color: Theme.text }
        Text { id: nt; anchors.right: parent.right; anchors.verticalCenter: parent.verticalCenter
               font.family: Theme.font; font.pixelSize: 11; color: Theme.tertiary }
    }

    PageHeader {
        id: header
        anchors.left: parent.left
        anchors.right: parent.right
        title: "Objects"
        subtitle: "Things the camera looks for · drag a box on the picture to track something new"
        MacButton {
            icon: "camera"
            text: page.frozen ? "Back to live" : "Pause"
            enabled: page.running || page.frozen
            onClicked: page.frozen ? page.cancelBox() : page.freeze(true, false)
        }
    }

    RowLayout {
        anchors.top: header.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.leftMargin: 18
        anchors.rightMargin: 18
        anchors.bottomMargin: 18
        spacing: 16

        // ---------------------------------------------------------------- stage
        Item {
            id: stageArea
            Layout.fillWidth: true
            Layout.fillHeight: true
            readonly property real ar: page.showStill
                ? Math.max(0.2, (page.st.stillW || 16) / Math.max(1, page.st.stillH || 9))
                : (vo.sourceRect.width > 0 ? Math.max(0.2, vo.sourceRect.width / Math.max(1, vo.sourceRect.height)) : 16 / 9)
            Rectangle {
                id: stage
                anchors.centerIn: parent
                width: Math.min(parent.width, parent.height * stageArea.ar)
                height: width / stageArea.ar
                radius: 14
                color: "#0B0B0C"
                VideoOutput {               // live: the same frames as the Live page (one conversion, two views)
                    id: vo
                    anchors.fill: parent
                    fillMode: VideoOutput.PreserveAspectFit
                    visible: !page.showStill
                    Component.onCompleted: backend.addVideoSink(vo.videoSink)
                    Component.onDestruction: backend.removeVideoSink(vo.videoSink)
                }
                Image {
                    id: still
                    anchors.fill: parent
                    visible: page.showStill
                    source: page.showStill ? "image://places/still?v=" + page.st.stillVersion : ""
                    fillMode: Image.PreserveAspectFit
                    cache: false
                    smooth: true
                    mipmap: true
                }
                Item {
                    id: area
                    x: page.showStill ? (still.width - still.paintedWidth) / 2 : vo.contentRect.x
                    y: page.showStill ? (still.height - still.paintedHeight) / 2 : vo.contentRect.y
                    width: page.showStill ? still.paintedWidth : vo.contentRect.width
                    height: page.showStill ? still.paintedHeight : vo.contentRect.height
                    visible: page.showStill || page.running

                    ObjectOverlay {
                        id: dets
                        anchors.fill: parent
                        // frozen: detections of exactly this still, so click-to-track crops the right region
                        model: page.showStill ? svc.stillObjects : svc.sceneObjects
                        showConf: true
                        opacity: page.dragging || page.asking ? 0.35 : 1
                    }
                    MouseArea {
                        id: dragArea
                        anchors.fill: parent
                        enabled: !page.asking
                        cursorShape: Qt.CrossCursor
                        hoverEnabled: true
                        function nx(x) { return Math.max(0, Math.min(1, x / Math.max(1, width))) }
                        function ny(y) { return Math.max(0, Math.min(1, y / Math.max(1, height))) }
                        onPressed: (m) => {
                            var px = nx(m.x), py = ny(m.y)
                            page.pressHit = dets.hit(px, py)
                            // freeze the frame being looked at. On a detection, prefer the detector's own frame so the
                            // box fits it exactly; otherwise the newest frame (what is on screen right now).
                            if (!page.frozen) page.freeze(page.pressHit !== null, true)
                            page.ax = page.bx = px; page.ay = page.by = py; page.dragging = true
                        }
                        onPositionChanged: (m) => { if (page.dragging) { page.bx = nx(m.x); page.by = ny(m.y) } }
                        onCanceled: { page.dragging = false; if (page.autoFrozen) page.cancelBox() }
                        onReleased: (m) => {
                            if (!page.dragging) return
                            page.dragging = false
                            var wpx = Math.abs(page.bx - page.ax) * width, hpx = Math.abs(page.by - page.ay) * height
                            if (wpx >= page.minPx && hpx >= page.minPx) { page.ask(""); return }
                            // a click on a detection: track more like it (the still's own box when it has one)
                            var o = (page.showStill ? dets.hit(page.ax, page.ay) : null) || page.pressHit
                            if (o) {
                                page.ax = o.x1; page.ay = o.y1; page.bx = o.x2; page.by = o.y2
                                page.ask(o.kind === "visual" ? o.name : "")
                            } else if (page.autoFrozen) {
                                page.cancelBox()                        // a click on nothing: straight back to live
                            }
                        }
                    }
                    Rectangle {
                        id: box
                        visible: page.dragging || page.asking
                        x: Math.min(page.ax, page.bx) * area.width
                        y: Math.min(page.ay, page.by) * area.height
                        width: Math.abs(page.bx - page.ax) * area.width
                        height: Math.abs(page.by - page.ay) * area.height
                        radius: 4
                        color: Qt.rgba(Theme.accent.r, Theme.accent.g, Theme.accent.b, 0.16)
                        border.width: 2
                        border.color: (width >= page.minPx && height >= page.minPx) ? Theme.accent : Theme.orange
                    }
                    // inline "track this" popup next to the box
                    Rectangle {
                        id: pop
                        visible: page.asking
                        z: 20
                        width: 250
                        height: popCol.implicitHeight + 24
                        radius: 12
                        color: Theme.dark ? "#2C2C30" : "#FFFFFF"
                        border.width: 0.5
                        border.color: Theme.hairline
                        readonly property real rx: box.x + box.width + 10
                        x: rx + width <= area.width ? rx : Math.max(0, Math.min(area.width - width, box.x - width - 10))
                        y: Math.max(0, Math.min(area.height - height, box.y))
                        MouseArea { anchors.fill: parent; acceptedButtons: Qt.AllButtons }    // (not the picture under it)
                        Column {
                            id: popCol
                            x: 12; y: 12
                            width: parent.width - 24
                            spacing: 8
                            Text {
                                text: "Track this object"
                                font.family: Theme.font; font.pixelSize: 13; font.weight: Font.DemiBold
                                color: Theme.text
                            }
                            Text {
                                width: parent.width
                                wrapMode: Text.WordWrap
                                text: "Give it a name. Use the same name again to add another example of it."
                                font.family: Theme.font; font.pixelSize: 11
                                color: Theme.secondary
                            }
                            MacField {
                                id: nameField
                                width: parent.width
                                placeholderText: "e.g. Sam's mug"
                                maximumLength: 40
                                property var hints: []
                                onTextChanged: hints = page.asking ? svc.visualNames(text) : []
                                onAccepted: page.track()
                                Keys.onEscapePressed: page.cancelBox()
                            }
                            Repeater {
                                model: nameField.hints
                                delegate: Rectangle {
                                    width: popCol.width
                                    height: 24
                                    radius: 6
                                    color: hma.containsMouse ? Theme.hover : "transparent"
                                    Text {
                                        x: 8
                                        anchors.verticalCenter: parent.verticalCenter
                                        width: parent.width - 16
                                        elide: Text.ElideRight
                                        text: "Add an example to “" + modelData + "”"
                                        font.family: Theme.font; font.pixelSize: 12
                                        color: Theme.accent
                                    }
                                    MouseArea { id: hma; anchors.fill: parent; hoverEnabled: true
                                                cursorShape: Qt.PointingHandCursor; onClicked: nameField.text = modelData }
                                }
                            }
                            Row {
                                anchors.right: parent.right
                                spacing: 8
                                MacButton { text: "Cancel"; onClicked: page.cancelBox() }
                                MacButton { kind: "primary"; icon: "target"; text: "Track"; onClicked: page.track() }
                            }
                        }
                    }
                }
                Repeater {
                    model: 4
                    delegate: CornerMask {
                        size: stage.radius
                        corner: index
                        fill: Theme.window
                        x: (index % 2) ? stage.width - size : 0
                        y: (index > 1) ? stage.height - size : 0
                        z: 9
                    }
                }
                Column {
                    anchors.centerIn: parent
                    width: Math.min(parent.width - 40, 360)
                    spacing: 12
                    visible: !page.showStill && !page.running
                    Rectangle {
                        anchors.horizontalCenter: parent.horizontalCenter
                        width: 56; height: 56; radius: 28
                        color: Qt.rgba(1, 1, 1, 0.08)
                        Icon { anchors.centerIn: parent; name: "cube"; size: 26; color: "#C7C7CC" }
                    }
                    Text {
                        width: parent.width
                        horizontalAlignment: Text.AlignHCenter
                        text: "Waiting for the camera"
                        color: "white"; font.family: Theme.font; font.pixelSize: 15; font.weight: Font.DemiBold
                    }
                    Text {
                        width: parent.width
                        horizontalAlignment: Text.AlignHCenter
                        wrapMode: Text.WordWrap
                        text: "Once the picture is live, drag a box around anything you want the camera to keep track of."
                        color: Qt.rgba(1, 1, 1, 0.66); font.family: Theme.font; font.pixelSize: 12
                    }
                }
                Rectangle {
                    anchors.horizontalCenter: parent.horizontalCenter
                    anchors.bottom: parent.bottom
                    anchors.bottomMargin: 12
                    visible: (page.showStill || page.running) && !page.asking
                    width: Math.min(parent.width - 24, hintText.implicitWidth + 24)
                    height: 26
                    radius: 13
                    z: 9
                    color: Qt.rgba(0.08, 0.08, 0.09, 0.66)
                    Text {
                        id: hintText
                        anchors.fill: parent
                        anchors.leftMargin: 12
                        anchors.rightMargin: 12
                        verticalAlignment: Text.AlignVCenter
                        horizontalAlignment: Text.AlignHCenter
                        elide: Text.ElideRight
                        text: page.dragging ? "Release to track what's in the box · Esc cancels"
                            : page.showStill ? "Paused · drag a box around something to track it · Esc goes back to live"
                            : "Live · drag a box around something to track it · click a detection to track more like it"
                        color: Qt.rgba(1, 1, 1, 0.85); font.family: Theme.font; font.pixelSize: 11
                    }
                }
            }
        }

        // ---------------------------------------------------------------- side panel
        Flickable {
            Layout.fillHeight: true
            Layout.preferredWidth: 290
            contentWidth: 290
            contentHeight: side.implicitHeight + 8
            clip: true
            boundsBehavior: Flickable.StopAtBounds
            ScrollBar.vertical: ScrollBar { policy: ScrollBar.AsNeeded }

            Column {
                id: side
                width: 290
                spacing: 12

                // ------------------------------------------------ detection on/off + how often
                Rectangle {
                    id: rateCard
                    width: side.width
                    height: rateCol.implicitHeight + 20
                    radius: 10
                    color: Theme.group
                    readonly property var rates: [0.2, 0.33, 0.5, 1, 2, 3, 5]
                    readonly property bool on: backend.settings.scene_enable === true
                    property int preview: -1                       // slider position while dragging
                    function nearest(hz) {
                        var best = 0
                        for (var i = 0; i < rates.length; i++)
                            if (Math.abs(rates[i] - hz) < Math.abs(rates[best] - hz)) best = i
                        return best
                    }
                    function rateText(hz) {
                        if (!(hz > 0)) return "-"
                        if (hz >= 0.95) return Math.abs(hz - 1) < 0.05 ? "Once a second" : (Math.round(hz * 10) / 10) + "× a second"
                        var s = 1 / hz
                        return "Every " + (s < 9.5 ? Math.round(s * 10) / 10 : Math.round(s)) + " s"
                    }
                    readonly property int current: nearest(backend.settings.scene_hz || 1)
                    Column {
                        id: rateCol
                        x: 12; y: 10
                        width: parent.width - 24
                        spacing: 10
                        Item {
                            width: parent.width
                            height: 22
                            Text {
                                anchors.verticalCenter: parent.verticalCenter
                                text: "Object detection"
                                font.family: Theme.font; font.pixelSize: 13; font.weight: Font.DemiBold
                                color: Theme.text
                            }
                            MacSwitch {
                                anchors.right: parent.right
                                anchors.verticalCenter: parent.verticalCenter
                                checked: rateCard.on
                                onToggled: (v) => backend.setSetting("scene_enable", v)
                            }
                        }
                        Text {
                            visible: !rateCard.on
                            width: parent.width
                            wrapMode: Text.WordWrap
                            text: "Off: no objects, doors or furniture are detected, and phone use and holding things can't be spotted. Faces and people are unaffected."
                            font.family: Theme.font; font.pixelSize: 11
                            color: Theme.secondary
                        }
                        Column {
                            visible: rateCard.on
                            width: parent.width
                            spacing: 8
                            Item {
                                width: parent.width
                                height: 16
                                Text {
                                    anchors.verticalCenter: parent.verticalCenter
                                    text: "How often"
                                    font.family: Theme.font; font.pixelSize: 12
                                    color: Theme.text
                                }
                                Text {
                                    anchors.right: parent.right
                                    anchors.verticalCenter: parent.verticalCenter
                                    text: rateCard.rateText(rateCard.rates[rateCard.preview >= 0 ? rateCard.preview : rateCard.current])
                                    font.family: Theme.font; font.pixelSize: 12; font.weight: Font.DemiBold
                                    color: Theme.accent
                                }
                            }
                            MacSlider {
                                width: parent.width
                                count: rateCard.rates.length
                                index: rateCard.current
                                onMoving: (i) => rateCard.preview = i
                                onPicked: (i) => { rateCard.preview = -1; backend.setSetting("scene_hz", rateCard.rates[i]) }
                            }
                            Item {
                                width: parent.width
                                height: 12
                                Text { text: "Slower, lighter"; font.family: Theme.font; font.pixelSize: 10; color: Theme.tertiary }
                                Text { anchors.right: parent.right; text: "Faster, heavier"
                                       font.family: Theme.font; font.pixelSize: 10; color: Theme.tertiary }
                            }
                            Rectangle { width: parent.width; height: 1; color: Theme.separator }
                            Item {
                                width: parent.width
                                height: 22
                                Text {
                                    anchors.verticalCenter: parent.verticalCenter
                                    text: "Keep video smooth"
                                    font.family: Theme.font; font.pixelSize: 12
                                    color: Theme.text
                                }
                                MacSwitch {
                                    anchors.right: parent.right
                                    anchors.verticalCenter: parent.verticalCenter
                                    checked: backend.settings.scene_governor !== false
                                    onToggled: (v) => backend.setSetting("scene_governor", v)
                                }
                            }
                            Text {
                                width: parent.width
                                wrapMode: Text.WordWrap
                                text: backend.settings.scene_governor === false
                                      ? "Runs at the chosen rate even if the video stutters."
                                      : page.vs.slowed === true
                                        ? "Slowed to " + rateCard.rateText(page.vs.hz).toLowerCase() + " right now so the video stays smooth. Turn this off to force the chosen rate."
                                        : "Slows down by itself if detection makes the video stutter."
                                font.family: Theme.font; font.pixelSize: 11
                                color: page.vs.slowed === true && backend.settings.scene_governor !== false ? Theme.orange : Theme.secondary
                            }
                        }
                    }
                }

                // ------------------------------------------------ status
                Rectangle {
                    width: side.width
                    height: statusCol.implicitHeight + 20
                    radius: 10
                    color: Theme.group
                    Column {
                        id: statusCol
                        x: 12; y: 10
                        width: parent.width - 24
                        spacing: 8
                        Row {
                            spacing: 8
                            width: parent.width
                            Item {
                                width: 16; height: 16
                                anchors.verticalCenter: parent.verticalCenter
                                Spinner { anchors.fill: parent; visible: page.vs.busy === true }
                                Rectangle {
                                    visible: page.vs.busy !== true
                                    anchors.centerIn: parent
                                    width: 8; height: 8; radius: 4
                                    color: page.vs.state === "ok" ? Theme.green : page.vs.state === "error" ? Theme.red
                                           : page.vs.state === "setup" ? Theme.orange : Theme.gray
                                }
                            }
                            Text {
                                width: parent.width - 24
                                anchors.verticalCenter: parent.verticalCenter
                                elide: Text.ElideRight
                                text: page.vs.label || ""
                                font.family: Theme.font; font.pixelSize: 13; font.weight: Font.DemiBold
                                color: Theme.text
                            }
                        }
                        Text {
                            width: parent.width
                            visible: text !== "" && text !== page.vs.command
                            wrapMode: Text.WordWrap
                            maximumLineCount: 4
                            elide: Text.ElideRight
                            text: page.vs.detail || ""
                            font.family: Theme.font; font.pixelSize: 11
                            color: page.vs.state === "error" ? Theme.red : Theme.secondary
                            lineHeight: 1.12
                        }
                        Rectangle {
                            visible: (page.vs.command || "") !== ""
                            width: parent.width
                            height: cmd.implicitHeight + 16
                            radius: 7
                            color: Theme.field
                            border.width: 0.5
                            border.color: Theme.fieldBorder
                            TextEdit {
                                id: cmd
                                x: 8; y: 8
                                width: parent.width - 16
                                readOnly: true
                                selectByMouse: true
                                wrapMode: TextEdit.WrapAnywhere
                                text: page.vs.command || ""
                                font.family: "Consolas"; font.pixelSize: 11
                                color: Theme.text
                                selectionColor: Theme.accent
                            }
                        }
                        Row {
                            spacing: 8
                            visible: (page.vs.command || "") !== "" || page.vs.state === "error"
                            MacButton { small: true; icon: "copy"; text: "Copy command"; visible: (page.vs.command || "") !== ""
                                        onClicked: svc.copyText(page.vs.command) }
                            MacButton { small: true; icon: "replay"; text: "Try again"; onClicked: svc.retryVocab() }
                        }
                        MacButton {
                            visible: page.vs.canOptimize === true
                            small: true; kind: "ghost"; icon: "bolt"; text: "Optimize for GPU (takes minutes)"
                            onClicked: svc.optimizeScene()
                        }
                    }
                }

                // ------------------------------------------------ common things
                SectionTitle {
                    text: "Common things"
                    note: (page.vs.enabledNow || 0) + " of " + svc.vocabCommon.count + " on"
                }
                Rectangle {
                    width: side.width
                    height: commonCol.implicitHeight
                    radius: 10
                    color: Theme.group
                    border.width: Theme.dark ? 0 : 0.5
                    border.color: Theme.separator
                    visible: svc.vocabCommon.count > 0
                    Column {
                        id: commonCol
                        width: parent.width
                        Repeater {
                            model: svc.vocabCommon
                            delegate: Item {
                                width: commonCol.width
                                visible: page.expanded || model.order < Math.max(page.vs.commonOn || 0, 6)
                                height: visible ? (model.required ? 42 : 34) : 0
                                Column {
                                    anchors.left: parent.left
                                    anchors.leftMargin: 12
                                    anchors.right: ctl.left
                                    anchors.rightMargin: 8
                                    anchors.verticalCenter: parent.verticalCenter
                                    spacing: 1
                                    Text {
                                        width: parent.width
                                        elide: Text.ElideRight
                                        text: page.cap(model.name) + (model.stateText ? "  ·  " + model.stateText : "")
                                        font.family: Theme.font; font.pixelSize: 13
                                        color: Theme.text
                                    }
                                    Text {
                                        width: parent.width
                                        visible: model.required
                                        elide: Text.ElideRight
                                        text: page.cap(model.reason)
                                        font.family: Theme.font; font.pixelSize: 11
                                        color: Theme.tertiary
                                    }
                                }
                                Row {
                                    id: ctl
                                    anchors.right: parent.right
                                    anchors.rightMargin: 10
                                    anchors.verticalCenter: parent.verticalCenter
                                    spacing: 6
                                    BellToggle {
                                        anchors.verticalCenter: parent.verticalCenter
                                        on: model.events
                                        opacity: model.enabled ? 1 : 0.35
                                        onToggled: (v) => svc.setVocabEvents(model.key, v)
                                    }
                                    MacSwitch {
                                        anchors.verticalCenter: parent.verticalCenter
                                        checked: model.enabled
                                        opacity: model.required ? 0.45 : 1
                                        onToggled: (v) => svc.setVocabEnabled(model.key, v)
                                    }
                                }
                            }
                        }
                    }
                }
                MacButton {
                    visible: svc.vocabCommon.count > Math.max(page.vs.commonOn || 0, 6)
                    kind: "ghost"; small: true
                    icon: page.expanded ? "minus" : "plus"
                    text: page.expanded ? "Show fewer" : "Show all " + svc.vocabCommon.count
                    onClicked: page.expanded = !page.expanded
                }

                // ------------------------------------------------ custom words
                SectionTitle { text: "Custom words"; note: svc.vocabWords.count > 0 ? String(svc.vocabWords.count) : "" }
                Row {
                    width: side.width
                    spacing: 8
                    MacField {
                        id: wordField
                        width: side.width - addBtn.width - 8
                        placeholderText: "Add something to look for…"
                        maximumLength: 40
                        onAccepted: { if (text.trim() !== "") { svc.addVocabText(text); text = "" } }
                    }
                    MacButton {
                        id: addBtn
                        anchors.verticalCenter: parent.verticalCenter
                        icon: "plus"; text: "Add"
                        onClicked: { if (wordField.text.trim() !== "") { svc.addVocabText(wordField.text); wordField.text = "" } }
                    }
                }
                Rectangle {
                    width: side.width
                    height: wordsCol.implicitHeight
                    radius: 10
                    color: Theme.group
                    border.width: Theme.dark ? 0 : 0.5
                    border.color: Theme.separator
                    visible: svc.vocabWords.count > 0
                    Column {
                        id: wordsCol
                        width: parent.width
                        Repeater {
                            model: svc.vocabWords
                            delegate: Item {
                                width: wordsCol.width
                                height: 40
                                Rectangle {
                                    visible: index > 0
                                    anchors.top: parent.top; anchors.left: parent.left; anchors.leftMargin: 40
                                    anchors.right: parent.right; height: 1; color: Theme.separator
                                }
                                Icon { x: 12; anchors.verticalCenter: parent.verticalCenter; name: "tag"; size: 16; color: Theme.green }
                                Column {
                                    x: 40
                                    width: parent.width - 40 - wctl.width - 16
                                    anchors.verticalCenter: parent.verticalCenter
                                    spacing: 1
                                    Text {
                                        width: parent.width
                                        elide: Text.ElideRight
                                        text: model.name
                                        font.family: Theme.font; font.pixelSize: 13
                                        color: model.enabled ? Theme.text : Theme.tertiary
                                    }
                                    Text {
                                        width: parent.width
                                        visible: model.stateText !== ""
                                        elide: Text.ElideRight
                                        text: model.stateText
                                        font.family: Theme.font; font.pixelSize: 11
                                        color: model.stateKind === "error" ? Theme.red : model.stateKind === "setup" ? Theme.orange : Theme.secondary
                                    }
                                }
                                Row {
                                    id: wctl
                                    anchors.right: parent.right
                                    anchors.rightMargin: 8
                                    anchors.verticalCenter: parent.verticalCenter
                                    spacing: 2
                                    ConfPill { anchors.verticalCenter: parent.verticalCenter; conf: model.conf || 0; entryId: model.key }
                                    BellToggle { on: model.events; onToggled: (v) => svc.setVocabEvents(model.key, v) }
                                    MacButton { kind: "plain"; small: true; icon: "trash"; onClicked: svc.removeVocab(model.key) }
                                }
                            }
                        }
                    }
                }

                // ------------------------------------------------ visual prompts
                SectionTitle { text: "Your objects"; note: svc.vocabObjects.count > 0 ? String(svc.vocabObjects.count) : "" }
                Rectangle {
                    width: side.width
                    height: objCol.implicitHeight
                    radius: 10
                    color: Theme.group
                    border.width: Theme.dark ? 0 : 0.5
                    border.color: Theme.separator
                    visible: svc.vocabObjects.count > 0
                    Column {
                        id: objCol
                        width: parent.width
                        Repeater {
                            model: svc.vocabObjects
                            delegate: Item {
                                width: objCol.width
                                height: 44
                                Rectangle {
                                    visible: index > 0
                                    anchors.top: parent.top; anchors.left: parent.left; anchors.leftMargin: 52
                                    anchors.right: parent.right; height: 1; color: Theme.separator
                                }
                                Rectangle {
                                    id: thumbBox
                                    x: 10
                                    anchors.verticalCenter: parent.verticalCenter
                                    width: 32; height: 32; radius: 7
                                    color: "#0B0B0C"
                                    clip: true
                                    Image {
                                        anchors.fill: parent
                                        source: "image://vocab/" + model.thumb
                                        sourceSize: Qt.size(88, 88)
                                        fillMode: Image.PreserveAspectCrop
                                        asynchronous: true
                                        cache: false
                                    }
                                }
                                Column {
                                    x: 52
                                    width: parent.width - 52 - octl.width - 16
                                    anchors.verticalCenter: parent.verticalCenter
                                    spacing: 1
                                    Text {
                                        width: parent.width
                                        elide: Text.ElideRight
                                        text: model.name
                                        font.family: Theme.font; font.pixelSize: 13
                                        color: Theme.text
                                    }
                                    Text {
                                        width: parent.width
                                        elide: Text.ElideRight
                                        text: model.examples + (model.examples === 1 ? " example" : " examples")
                                              + (model.stateText ? " · " + model.stateText : "")
                                        font.family: Theme.font; font.pixelSize: 11
                                        color: model.stateKind === "error" ? Theme.red : Theme.secondary
                                    }
                                }
                                Row {
                                    id: octl
                                    anchors.right: parent.right
                                    anchors.rightMargin: 8
                                    anchors.verticalCenter: parent.verticalCenter
                                    spacing: 2
                                    ConfPill { anchors.verticalCenter: parent.verticalCenter; conf: model.conf || 0; entryId: model.key }
                                    BellToggle { on: model.events; onToggled: (v) => svc.setVocabEvents(model.key, v) }
                                    MacButton { kind: "plain"; small: true; icon: "trash"; onClicked: svc.removeVocab(model.key) }
                                }
                            }
                        }
                    }
                }
                Text {
                    visible: svc.vocabObjects.count === 0
                    width: side.width
                    wrapMode: Text.WordWrap
                    text: "Drag a box around something on the picture to teach it - a mug, a toy, a bag. More examples (boxes on other pictures, same name) make it more reliable."
                    font.family: Theme.font; font.pixelSize: 12
                    color: Theme.tertiary
                    lineHeight: 1.15
                }
                Text {
                    width: side.width
                    wrapMode: Text.WordWrap
                    text: "The bell turns events on: “appeared” / “gone”, with who was near it."
                    font.family: Theme.font; font.pixelSize: 11
                    color: Theme.tertiary
                    lineHeight: 1.15
                }
            }
        }
    }
}
