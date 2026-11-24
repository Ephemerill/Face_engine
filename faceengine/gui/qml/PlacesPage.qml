import QtQuick
import QtQuick.Layouts
import QtQuick.Controls.Basic
import "."

// Places: doors, zones and furniture drawn on a frozen still of the camera view (editing on a still needs no
// second video sink). Places follow camera moves once a reference view is set.
Item {
    id: page
    readonly property var st: svc.state
    readonly property var al: st.align || ({})
    property string sel: ""
    readonly property var kinds: [
        { k: "zone", t: "Zone", i: "zone" }, { k: "door", t: "Door", i: "door" }, { k: "couch", t: "Couch", i: "couch" },
        { k: "bed", t: "Bed", i: "couch" }, { k: "fridge", t: "Fridge", i: "fridge" }, { k: "line", t: "Tripwire", i: "line" }
    ]

    onVisibleChanged: if (visible && backend.status === "running" && !page.st.hasStill) svc.captureStill()
    Connections {
        target: backend
        function onStatusChanged() { if (page.visible && backend.status === "running" && !page.st.hasStill) svc.captureStill() }
    }

    PageHeader {
        id: header
        anchors.left: parent.left
        anchors.right: parent.right
        title: "Places"
        subtitle: !page.st.placesReady ? "Places aren't available right now"
                  : page.st.placeCount === 0 ? "Draw doors and zones on the picture: events say who went where"
                  : page.st.placeCount + (page.st.placeCount === 1 ? " place" : " places") + "  ·  " + (page.al.text || "")
        MacButton { icon: "camera"; text: "Capture view"; onClicked: svc.captureStill() }
        Row {
            spacing: 8
            Spinner { visible: page.st.proposing === true; width: 16; height: 16; anchors.verticalCenter: parent.verticalCenter }
            MacButton {
                icon: "scan"
                text: page.st.proposing ? "Looking…" : "Detect doors & furniture"
                enabled: !page.st.proposing
                opacity: enabled ? 1 : 0.6
                onClicked: svc.proposePlaces()
            }
        }
        MacButton { icon: "pin"; text: "Set as reference"; onClicked: svc.setReference() }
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

        // ---------------------------------------------------------------- stage: the frozen still
        Item {
            id: stageArea
            Layout.fillWidth: true
            Layout.fillHeight: true
            readonly property real ar: Math.max(0.2, (page.st.stillW || 16) / Math.max(1, page.st.stillH || 9))
            Rectangle {
                id: stage
                anchors.centerIn: parent
                width: Math.min(parent.width, parent.height * stageArea.ar)
                height: width / stageArea.ar
                radius: 14
                color: "#0B0B0C"
                Image {
                    id: still
                    anchors.fill: parent
                    source: page.st.hasStill ? "image://places/still?v=" + page.st.stillVersion : ""
                    fillMode: Image.PreserveAspectFit
                    cache: false
                    smooth: true
                    mipmap: true
                }
                Item {
                    id: area
                    x: (still.width - still.paintedWidth) / 2
                    y: (still.height - still.paintedHeight) / 2
                    width: still.paintedWidth
                    height: still.paintedHeight
                    visible: page.st.hasStill === true
                    MouseArea { anchors.fill: parent; z: -1; onClicked: page.sel = "" }
                    Repeater {
                        model: svc.places
                        delegate: PolygonEditor {
                            width: area.width
                            height: area.height
                            key: model.key
                            label: model.name
                            pts: model.spoly
                            line: model.sline
                            inside: model.sinside
                            tint: model.color
                            dashed: model.needsReview
                            selected: page.sel === model.key
                            onClicked: page.sel = model.key
                            onPointsEdited: (p) => svc.setPoints(model.key, p)
                            onLineEdited: (p) => svc.setLine(model.key, p)
                            onFlipRequested: svc.flipDoor(model.key)
                        }
                    }
                    Repeater {
                        model: svc.proposals
                        delegate: PolygonEditor {
                            width: area.width
                            height: area.height
                            key: model.key
                            label: model.name + " ?"
                            pts: model.poly
                            line: model.line
                            inside: model.inside
                            tint: Theme.orange
                            dashed: true
                            selected: page.sel === model.key
                            onClicked: page.sel = model.key
                            onPointsEdited: (p) => svc.setProposalPoints(model.key, p)
                            onLineEdited: (p) => svc.setProposalLine(model.key, p)
                            onFlipRequested: svc.flipProposal(model.key)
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
                    visible: !page.st.hasStill
                    Rectangle {
                        anchors.horizontalCenter: parent.horizontalCenter
                        width: 56; height: 56; radius: 28
                        color: Qt.rgba(1, 1, 1, 0.08)
                        Icon { anchors.centerIn: parent; name: "camera"; size: 26; color: "#C7C7CC" }
                    }
                    Text {
                        width: parent.width
                        horizontalAlignment: Text.AlignHCenter
                        text: "Capture the view to start"
                        color: "white"; font.family: Theme.font; font.pixelSize: 15; font.weight: Font.DemiBold
                    }
                    Text {
                        width: parent.width
                        horizontalAlignment: Text.AlignHCenter
                        wrapMode: Text.WordWrap
                        text: backend.status === "running" ? "Places are drawn on a still picture of the camera view."
                                                           : "The camera is still starting."
                        color: Qt.rgba(1, 1, 1, 0.66); font.family: Theme.font; font.pixelSize: 12
                    }
                    MacButton {
                        anchors.horizontalCenter: parent.horizontalCenter
                        kind: "primary"; icon: "camera"; text: "Capture view"
                        visible: backend.status === "running"
                        onClicked: svc.captureStill()
                    }
                }
                // hint along the bottom of the picture
                Rectangle {
                    anchors.horizontalCenter: parent.horizontalCenter
                    anchors.bottom: parent.bottom
                    anchors.bottomMargin: 12
                    visible: page.st.hasStill === true
                    width: Math.min(parent.width - 24, hint.implicitWidth + 24)
                    height: 26
                    radius: 13
                    z: 9
                    color: Qt.rgba(0.08, 0.08, 0.09, 0.66)
                    Text {
                        id: hint
                        anchors.fill: parent
                        anchors.leftMargin: 12
                        anchors.rightMargin: 12
                        verticalAlignment: Text.AlignVCenter
                        horizontalAlignment: Text.AlignHCenter
                        elide: Text.ElideRight
                        text: page.sel === "" ? "Click a place to edit it" : "Drag the corners · + adds a corner · right-click a corner removes it"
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

                // alignment pill
                Rectangle {
                    width: parent.width
                    height: 34
                    radius: 10
                    color: Theme.group
                    readonly property color tone: page.al.status === "ok" ? Theme.green : page.al.status === "moved" ? Theme.orange
                                                  : page.al.status === "lost" ? Theme.red : Theme.gray
                    Row {
                        anchors.left: parent.left
                        anchors.leftMargin: 12
                        anchors.verticalCenter: parent.verticalCenter
                        spacing: 8
                        Rectangle { width: 8; height: 8; radius: 4; color: parent.parent.tone; anchors.verticalCenter: parent.verticalCenter }
                        Text {
                            width: 200
                            elide: Text.ElideRight
                            text: page.al.text || "Places unavailable"
                            font.family: Theme.font; font.pixelSize: 12; font.weight: Font.Medium
                            color: Theme.text
                            anchors.verticalCenter: parent.verticalCenter
                        }
                    }
                    MacButton {
                        anchors.right: parent.right
                        anchors.rightMargin: 6
                        anchors.verticalCenter: parent.verticalCenter
                        visible: page.al.status === "lost" || page.al.status === "moved"
                        kind: "plain"; small: true; icon: "replay"
                        onClicked: svc.realignNow()
                    }
                }

                // ------------------------------------------------ proposals
                Text {
                    visible: svc.proposals.count > 0
                    text: "Suggestions"
                    font.family: Theme.font; font.pixelSize: 13; font.weight: Font.DemiBold
                    color: Theme.text
                }
                Repeater {
                    model: svc.proposals
                    delegate: Rectangle {
                        id: card
                        width: side.width
                        height: 64
                        radius: 10
                        color: page.sel === model.key ? Theme.accentSoft : Theme.group
                        border.width: 0.5
                        border.color: Theme.separator
                        property int kindIndex: model.kindIndex
                        readonly property var kindKeys: ["door", "zone", "couch", "bed", "fridge"]
                        MouseArea { anchors.fill: parent; onClicked: page.sel = model.key }
                        Row {
                            x: 8; y: 7
                            spacing: 6
                            Text {
                                width: 58
                                anchors.verticalCenter: parent.verticalCenter
                                elide: Text.ElideRight
                                text: model.cls + "\n" + Math.round(model.conf * 100) + "%"
                                font.family: Theme.font; font.pixelSize: 11
                                color: Theme.secondary
                                lineHeight: 0.95
                            }
                            MacField {
                                id: pname
                                width: 128
                                implicitHeight: 26
                                text: model.name
                                onAccepted: svc.confirmProposal(model.key, text, card.kindKeys[card.kindIndex])
                            }
                            MacButton {
                                kind: "primary"; small: true; icon: "check"
                                anchors.verticalCenter: parent.verticalCenter
                                onClicked: svc.confirmProposal(model.key, pname.text, card.kindKeys[card.kindIndex])
                            }
                            MacButton {
                                kind: "plain"; small: true; icon: "close"
                                anchors.verticalCenter: parent.verticalCenter
                                onClicked: svc.dismissProposal(model.key)
                            }
                        }
                        Segmented {
                            x: 8
                            y: 38
                            width: card.width - 16
                            implicitHeight: 20
                            options: ["Door", "Zone", "Couch", "Bed", "Fridge"]
                            current: card.kindIndex
                            onPicked: (i) => card.kindIndex = i
                        }
                    }
                }

                // ------------------------------------------------ places
                Text {
                    text: "Places"
                    font.family: Theme.font; font.pixelSize: 13; font.weight: Font.DemiBold
                    color: Theme.text
                }
                Rectangle {
                    width: side.width
                    height: Math.max(placesCol.implicitHeight, 1)
                    radius: 10
                    color: Theme.group
                    border.width: Theme.dark ? 0 : 0.5
                    border.color: Theme.separator
                    visible: svc.places.count > 0
                    Column {
                        id: placesCol
                        width: parent.width
                        Repeater {
                            model: svc.places
                            delegate: Item {
                                id: prow
                                width: placesCol.width
                                height: 44
                                property bool renaming: false
                                Rectangle {
                                    anchors.fill: parent
                                    anchors.margins: 3
                                    radius: 7
                                    color: page.sel === model.key ? Theme.selection : (rowMa.containsMouse ? Theme.hover : "transparent")
                                }
                                Rectangle {
                                    visible: index > 0
                                    anchors.top: parent.top
                                    anchors.left: parent.left
                                    anchors.leftMargin: 46
                                    anchors.right: parent.right
                                    height: 1
                                    color: Theme.separator
                                }
                                MouseArea {
                                    id: rowMa
                                    anchors.fill: parent
                                    hoverEnabled: true
                                    onClicked: page.sel = model.key
                                    onDoubleClicked: { prow.renaming = true; renameField.forceActiveFocus(); renameField.selectAll() }
                                }
                                Rectangle {
                                    id: tile
                                    x: 10
                                    anchors.verticalCenter: parent.verticalCenter
                                    width: 26; height: 26; radius: 7
                                    color: model.color
                                    Icon { anchors.centerIn: parent; name: model.icon; size: 16; stroke: 1.8; color: "white" }
                                    MouseArea {
                                        anchors.fill: parent
                                        cursorShape: Qt.PointingHandCursor
                                        onClicked: { kindMenu.target = model.key; kindMenu.popup(tile, 0, tile.height + 4) }
                                    }
                                }
                                Column {
                                    anchors.left: tile.right
                                    anchors.leftMargin: 10
                                    anchors.right: tools.left
                                    anchors.rightMargin: 6
                                    anchors.verticalCenter: parent.verticalCenter
                                    visible: !prow.renaming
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
                                        text: model.label + (model.needsReview ? " · needs review" : "")
                                        font.family: Theme.font; font.pixelSize: 11
                                        color: model.needsReview ? Theme.orange : Theme.secondary
                                    }
                                }
                                MacField {
                                    id: renameField
                                    visible: prow.renaming
                                    anchors.left: tile.right
                                    anchors.leftMargin: 8
                                    anchors.right: tools.left
                                    anchors.rightMargin: 6
                                    anchors.verticalCenter: parent.verticalCenter
                                    implicitHeight: 26
                                    text: model.name
                                    onAccepted: { prow.renaming = false; if (text.trim() !== model.name) svc.renamePlace(model.key, text) }
                                    onActiveFocusChanged: if (!activeFocus) prow.renaming = false
                                    Keys.onEscapePressed: { prow.renaming = false; text = model.name }
                                }
                                Row {
                                    id: tools
                                    anchors.right: parent.right
                                    anchors.rightMargin: 8
                                    anchors.verticalCenter: parent.verticalCenter
                                    spacing: 2
                                    Rectangle {
                                        visible: model.needsReview
                                        width: 8; height: 8; radius: 4
                                        color: Theme.orange
                                        anchors.verticalCenter: parent.verticalCenter
                                    }
                                    Item { width: 4; height: 1; visible: model.needsReview }
                                    MacButton {
                                        visible: model.crossing
                                        kind: "plain"; small: true; icon: "flip"
                                        onClicked: svc.flipDoor(model.key)
                                    }
                                    MacButton {
                                        kind: "plain"; small: true; icon: "trash"
                                        onClicked: { if (page.sel === model.key) page.sel = ""; svc.deletePlace(model.key) }
                                    }
                                }
                            }
                        }
                    }
                }
                Text {
                    visible: svc.places.count === 0
                    width: side.width
                    wrapMode: Text.WordWrap
                    text: "No places yet. Add a zone or a door line, or let the detector suggest doors and furniture."
                    font.family: Theme.font; font.pixelSize: 12
                    color: Theme.tertiary
                    lineHeight: 1.15
                }
                Row {
                    spacing: 8
                    MacButton { icon: "zone"; text: "New zone"; enabled: page.st.placesReady === true; onClicked: svc.addPlace("zone") }
                    MacButton { icon: "door"; text: "New door line"; enabled: page.st.placesReady === true; onClicked: svc.addPlace("door") }
                }
                Text {
                    width: side.width
                    wrapMode: Text.WordWrap
                    text: "Doors count people going in and out (the arrow points inside). Zones and furniture count time spent there."
                    font.family: Theme.font; font.pixelSize: 11
                    color: Theme.tertiary
                    lineHeight: 1.15
                }
            }
        }
    }

    Menu {
        id: kindMenu
        property string target: ""
        Repeater {
            model: page.kinds
            delegate: MenuItem {
                text: modelData.t
                font.family: Theme.font
                font.pixelSize: 13
                onTriggered: svc.setPlaceKind(kindMenu.target, modelData.k)
            }
        }
    }
}
