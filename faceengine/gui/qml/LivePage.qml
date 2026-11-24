import QtQuick
import QtQuick.Window
import QtQuick.Layouts
import QtQuick.Effects
import QtQuick.Controls.Basic
import QtMultimedia
import "."

Item {
    id: page
    property bool inspector: true
    signal openPerson(int ident)
    signal importVideo()
    signal showUnknown()
    signal trackObject()
    readonly property var st: backend.stats
    readonly property var vid: backend.video
    readonly property bool isVideo: vid.active === true

    PageHeader {
        id: header
        anchors.left: parent.left
        anchors.right: parent.right
        title: page.isVideo ? "Video" : "Live"
        subtitle: backend.status === "running"
                  ? (page.isVideo ? (page.vid.name || "") + "  ·  " : "")
                    + (st.tracking || 0) + (st.tracking === 1 ? " person" : " people") + " in view"
                  : "Starting camera…"
        MacButton {
            visible: page.isVideo
            icon: "camera"
            text: "Back to camera"
            onClicked: backend.backToCamera()
        }
        MacButton {
            visible: !page.isVideo
            icon: "target"
            text: "Track object…"
            onClicked: page.trackObject()
        }
        MacButton {
            icon: "film"
            text: page.isVideo ? "Another video…" : "Import video…"
            onClicked: page.importVideo()
        }
        MacButton {
            kind: "plain"
            icon: "sidebar"
            onClicked: page.inspector = !page.inspector
        }
    }

    // keyboard transport while a video plays (text fields keep their own keys)
    Shortcut { sequence: "Space"; enabled: page.visible && page.isVideo && !namer.opened; onActivated: backend.videoToggle() }
    Shortcut { sequence: "Left"; enabled: page.visible && page.isVideo && !namer.opened; onActivated: backend.videoSkip(-5) }
    Shortcut { sequence: "Right"; enabled: page.visible && page.isVideo && !namer.opened; onActivated: backend.videoSkip(5) }

    RowLayout {
        anchors.top: header.bottom
        anchors.left: parent.left
        anchors.right: parent.right
        anchors.bottom: parent.bottom
        anchors.leftMargin: 18
        anchors.rightMargin: 18
        anchors.bottomMargin: 18
        spacing: page.inspector ? 16 : 0
        Behavior on spacing { NumberAnimation { duration: Theme.normal } }

        // ---------------------------------------------------------------- video stage
        Item {
            id: stageArea
            Layout.fillWidth: true
            Layout.fillHeight: true
            readonly property real ar: page.st.aspect || 16 / 9
        VideoBar {
            id: transport
            visible: page.isVideo
            anchors.bottom: parent.bottom
            anchors.horizontalCenter: parent.horizontalCenter
            width: Math.min(parent.width, Math.max(520, stage.width))
        }
        Item {
            id: stageBox
            anchors.left: parent.left
            anchors.right: parent.right
            anchors.top: parent.top
            anchors.bottom: page.isVideo ? transport.top : parent.bottom
            anchors.bottomMargin: page.isVideo ? 10 : 0
        Rectangle {
            id: stage
            anchors.centerIn: parent
            width: Math.min(parent.width, parent.height * stageArea.ar)
            height: width / stageArea.ar
            Behavior on width { NumberAnimation { duration: Theme.normal; easing.type: Easing.OutCubic } }
            radius: 14
            color: "#0B0B0C"

            VideoOutput {
                id: vo
                anchors.fill: parent
                fillMode: VideoOutput.PreserveAspectFit
                Component.onCompleted: backend.setVideoSink(vo.videoSink)
                function report() { backend.setViewport(width * Screen.devicePixelRatio, height * Screen.devicePixelRatio) }
                onWidthChanged: report()
                onHeightChanged: report()
            }
            Item {
                id: overlay
                x: vo.contentRect.x
                y: vo.contentRect.y
                width: vo.contentRect.width
                height: vo.contentRect.height
                ZoneOverlay { anchors.fill: parent; model: svc.places; visible: backend.settings.show_zones === true }
                ObjectOverlay { anchors.fill: parent; model: svc.sceneObjects; visible: backend.settings.show_objects === true }
                Repeater {
                    id: boxes
                    model: backend.live
                    delegate: PersonBox {
                        m: model
                        area: overlay
                        selected: backend.selected === model.key
                        onPicked: page.pick(model)
                    }
                }
            }
            // keep name labels from covering each other (people standing close / hugging)
            Timer {
                interval: 90; repeat: true; running: boxes.count > 1
                onTriggered: {
                    var items = []
                    for (var i = 0; i < boxes.count; i++) {
                        var it = boxes.itemAt(i)
                        if (it && it.m.alive && it.pillShown) items.push(it)
                    }
                    items.sort(function (a, b) { return (a.y + a.pillBaseY) - (b.y + b.pillBaseY) })
                    var placed = []
                    for (var k = 0; k < items.length; k++) {
                        var b = items[k]
                        var x = b.x + b.pillX, w = b.pillW, h = b.pillH
                        var shift = 0
                        for (var tries = 0; tries < 4; tries++) {
                            var y = b.y + b.pillBaseY - shift, hit = false
                            for (var p = 0; p < placed.length; p++) {
                                var q = placed[p]
                                if (x < q.x + q.w + 6 && x + w + 6 > q.x && y < q.y + q.h + 4 && y + h + 4 > q.y) { hit = true; break }
                            }
                            if (!hit) break
                            shift += h + 6
                        }
                        b.labelShift = shift
                        placed.push({ x: x, y: b.y + b.pillBaseY - shift, w: w, h: h })
                    }
                }
            }
            // rounded corners over the video (cheap static mask instead of an offscreen effect)
            Repeater {
                model: 4
                delegate: CornerMask {
                    size: stage.radius
                    corner: index
                    fill: Theme.window
                    x: (index % 2) ? stage.width - size : 0
                    y: (index > 1) ? stage.height - size : 0
                }
            }
            // waiting state
            Column {
                anchors.centerIn: parent
                spacing: 12
                visible: backend.status !== "running"
                Spinner { anchors.horizontalCenter: parent.horizontalCenter; color: "#8E8E93" }
                Text {
                    text: "Starting camera"
                    color: "#8E8E93"
                    font.family: Theme.font; font.pixelSize: 13
                }
            }
            // HUD
            Rectangle {
                anchors.left: parent.left
                anchors.bottom: parent.bottom
                anchors.margins: 14
                height: 30
                width: hud.implicitWidth + 24
                radius: 15
                color: Qt.rgba(0.08, 0.08, 0.09, 0.66)
                border.width: 0.5
                border.color: Qt.rgba(1, 1, 1, 0.16)
                visible: backend.status === "running"
                Row {
                    id: hud
                    anchors.centerIn: parent
                    spacing: 10
                    Rectangle {
                        id: hudDot
                        readonly property bool still: page.isVideo && (page.vid.paused === true || page.vid.ended === true
                                                                       || page.vid.warming === true)
                        width: 7; height: 7; radius: 3.5
                        color: page.isVideo ? "#0A84FF" : "#FF453A"
                        anchors.verticalCenter: parent.verticalCenter
                        onStillChanged: if (still) opacity = 0.6
                        SequentialAnimation on opacity { loops: Animation.Infinite; running: !hudDot.still
                            NumberAnimation { to: 0.35; duration: 900 } NumberAnimation { to: 1; duration: 900 } } }
                    Text {
                        text: !page.isVideo ? "LIVE" : page.vid.ended ? "ENDED" : page.vid.warming ? "PREPARING"
                              : page.vid.paused ? "PAUSED" : "VIDEO"
                        color: "white"; font.family: Theme.font; font.pixelSize: 11; font.weight: Font.Bold
                        anchors.verticalCenter: parent.verticalCenter
                    }
                    Text {
                        text: (st.fps || 0).toFixed(0) + " fps  ·  " + (st.frame || 0).toFixed(0) + " ms"
                        color: Qt.rgba(1, 1, 1, 0.8)
                        font.family: Theme.font; font.pixelSize: 11
                        anchors.verticalCenter: parent.verticalCenter
                    }
                }
            }
            // video: preparing (first frame through the pipeline; detector build for a new frame size)
            Rectangle {
                anchors.centerIn: parent
                visible: page.isVideo && page.vid.warming === true && backend.status === "running"
                width: Math.min(parent.width - 40, 380)
                height: warmCol.implicitHeight + 32
                radius: 14
                color: Qt.rgba(0.08, 0.08, 0.09, 0.78)
                border.width: 0.5
                border.color: Qt.rgba(1, 1, 1, 0.16)
                z: 6
                MouseArea { anchors.fill: parent; acceptedButtons: Qt.AllButtons }    // (not the boxes under it)
                Column {
                    id: warmCol
                    anchors.centerIn: parent
                    width: parent.width - 36
                    spacing: 10
                    Spinner { anchors.horizontalCenter: parent.horizontalCenter; color: "#C7C7CC" }
                    Text {
                        width: parent.width
                        horizontalAlignment: Text.AlignHCenter
                        text: "Preparing the video"
                        color: "white"; font.family: Theme.font; font.pixelSize: 14; font.weight: Font.DemiBold
                    }
                    Text {
                        width: parent.width
                        horizontalAlignment: Text.AlignHCenter
                        wrapMode: Text.WordWrap
                        text: page.st.detBuilding
                              ? "Setting up the detectors for this video's frame size. This happens once per size and can take a few minutes; playback starts by itself when it's ready."
                              : "Analysing the first frame…"
                        color: Qt.rgba(1, 1, 1, 0.72); font.family: Theme.font; font.pixelSize: 12
                        lineHeight: 1.2
                    }
                }
            }
            // detectors still being built (for a frame size just left behind, say): the picture is frozen meanwhile
            Rectangle {
                anchors.top: parent.top
                anchors.horizontalCenter: parent.horizontalCenter
                anchors.topMargin: 14
                visible: page.st.detBuilding === true && !(page.isVideo && page.vid.warming === true)
                         && backend.status === "running"
                width: buildRow.implicitWidth + 28
                height: 32
                radius: 16
                color: Qt.rgba(0.08, 0.08, 0.09, 0.78)
                border.width: 0.5
                border.color: Qt.rgba(1, 1, 1, 0.16)
                z: 6
                Row {
                    id: buildRow
                    anchors.centerIn: parent
                    spacing: 8
                    Spinner { width: 14; height: 14; color: "#C7C7CC"; anchors.verticalCenter: parent.verticalCenter }
                    Text {
                        text: "Setting up the detectors - the picture resumes in a moment"
                        color: "white"; font.family: Theme.font; font.pixelSize: 12
                        anchors.verticalCenter: parent.verticalCenter
                    }
                }
            }
            // video: finished
            Rectangle {
                id: endCard
                anchors.centerIn: parent
                visible: page.isVideo && page.vid.ended === true
                width: Math.min(Math.max(parent.width - 40, 240), 460)
                height: endCol.implicitHeight + 36
                radius: 14
                color: Qt.rgba(0.08, 0.08, 0.09, 0.82)
                border.width: 0.5
                border.color: Qt.rgba(1, 1, 1, 0.16)
                z: 6
                readonly property int seen: page.vid.seen || 0
                readonly property int fresh: page.vid.newUnnamed || 0
                readonly property int pending: page.vid.pending || 0
                MouseArea { anchors.fill: parent; acceptedButtons: Qt.AllButtons }    // (not the boxes under it)
                Column {
                    id: endCol
                    anchors.centerIn: parent
                    width: parent.width - 40
                    spacing: 12
                    Text {
                        width: parent.width
                        horizontalAlignment: Text.AlignHCenter
                        text: "End of video"
                        color: "white"; font.family: Theme.font; font.pixelSize: 16; font.weight: Font.Bold
                    }
                    Text {
                        width: parent.width
                        horizontalAlignment: Text.AlignHCenter
                        wrapMode: Text.WordWrap
                        lineHeight: 1.2
                        color: Qt.rgba(1, 1, 1, 0.75); font.family: Theme.font; font.pixelSize: 12
                        text: {
                            var a = endCard.seen === 0 ? "Nobody it already knew was in it."
                                  : "Recognised " + endCard.seen + (endCard.seen === 1 ? " person" : " people") + " it already knew."
                            var b = endCard.fresh > 0
                                  ? " " + endCard.fresh + (endCard.fresh === 1 ? " new person was" : " new people were") + " added to Unknown people - name them there."
                                  : endCard.pending > 0 ? " Faces of people it doesn't know are still being grouped."
                                  : ""
                            return a + b
                        }
                    }
                    Grid {
                        anchors.horizontalCenter: parent.horizontalCenter
                        columns: endCol.width < 430 ? 1 : 3
                        horizontalItemAlignment: Grid.AlignHCenter
                        spacing: 8
                        MacButton { kind: "primary"; icon: "replay"; text: "Play again"; onClicked: backend.videoRestart() }
                        MacButton { visible: endCard.fresh > 0; icon: "unknown"; text: "Review new people"; onClicked: page.showUnknown() }
                        MacButton { icon: "camera"; text: "Back to camera"; onClicked: backend.backToCamera() }
                    }
                }
            }
            GuidePanel {
                anchors.horizontalCenter: parent.horizontalCenter
                anchors.bottom: parent.bottom
                anchors.bottomMargin: 22
                z: 5
            }
            MouseArea {   // click on empty video clears the selection
                anchors.fill: parent
                z: -1
                onClicked: { backend.selected = 0; namer.close() }
            }
        }
        }

        }

        // ---------------------------------------------------------------- inspector
        Item {
            Layout.fillHeight: true
            Layout.preferredWidth: page.inspector ? 290 : 0
            clip: true
            Behavior on Layout.preferredWidth { NumberAnimation { duration: Theme.normal; easing.type: Easing.OutCubic } }

            Column {
                width: 290
                height: parent.height
                spacing: 12
                opacity: page.inspector ? 1 : 0
                Behavior on opacity { NumberAnimation { duration: Theme.normal } }

                Text {
                    text: "In view"
                    font.family: Theme.font; font.pixelSize: 13; font.weight: Font.DemiBold
                    color: Theme.text
                }
                ListView {
                    id: inView
                    width: parent.width
                    height: parent.height - statsCard.height - 40
                    spacing: 8
                    clip: true
                    model: backend.live
                    delegate: InViewCard {
                        width: inView.width
                        m: model
                        selected: backend.selected === model.key
                        onPicked: page.pick(model)
                        onOpenProfile: page.openPerson(model.ident)
                    }
                    Text {
                        anchors.centerIn: parent
                        visible: inView.count === 0 && backend.status === "running"
                        width: parent.width - 40
                        horizontalAlignment: Text.AlignHCenter
                        wrapMode: Text.WordWrap
                        text: page.isVideo && page.vid.paused && !page.vid.ended
                              ? "Paused.\nPress play to keep analysing the video."
                              : "Nobody in view yet.\nPeople appear here as soon as they're detected."
                        font.family: Theme.font; font.pixelSize: 12
                        color: Theme.tertiary
                        lineHeight: 1.2
                    }
                }
                StatsCard { id: statsCard; width: parent.width }
            }
        }
    }

    function pick(m) {
        if (backend.guide.active) { backend.guideBind(m.key); return }   // "this is me"
        backend.selected = m.key
        if (m.known && !m.unnamed) { page.openPerson(m.ident); return }
        namer.subjectKey = m.key
        namer.ident = m.known ? m.ident : 0
        if (page.isVideo) backend.videoHold(true)      // hold the picture while you type: they may walk off
        namer.open()
    }

    NamePopup { id: namer; onClosed: backend.videoHold(false) }
}
